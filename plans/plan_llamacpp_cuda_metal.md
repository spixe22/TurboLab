# План 2: Архитектура и план реализации Fused D-LSA и Adaptive Compute в `llama.cpp` одновременно под CUDA и Metal

> [!IMPORTANT]
> Данный документ полностью самодостаточен и содержит детальную спецификацию доработок `llama.cpp` / `ggml` для синхронной поддержки **Apple Metal** и **NVIDIA CUDA** (включая как Tensor Core MMA ядра, так и векторизованные декодинг-ядра `fattn-vec`).
> - **Оригинальная статья и эталонная концепция D-LSA**: [Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention).
> - **Методика обучения мапперов (проекторов $W_q, W_k$) с примерами кода**: см. [guide_training_dlsa_mappers.md](plans/guide_training_dlsa_mappers.md).

---

## 1. Общая архитектура интеграции в стек `llama.cpp` / `ggml`

В `llama.cpp` вычисления разделены на три уровня:
1. **Уровень графа модели (`src/models/*.cpp`, `src/llama-lsa.cpp`)**: формирует узлы `ggml_cgraph` и регистрирует входные дескрипторы `llm_graph_input_i`.
2. **Уровень контракта оператора (`ggml/include/ggml.h`, `ggml/src/ggml.c`)**: оператор `GGML_OP_FLASH_ATTN_EXT` принимает базовые входы `src[0]=Q`, `src[1]=K`, `src[2]=V`, `src[3]=mask`, `src[4]=sinks` и **расширенный вход прямых разреженных индексов `src[5]=selected_indices`** (`GGML_TYPE_I32`), устанавливаемый через `ggml_flash_attn_ext_set_sparse_idx(cur, selected_indices)`.
3. **Уровень аппаратных бэкендов (`ggml-metal` и `ggml-cuda`)**: исполняет фьюзированное чтение строк $K$ и $V$ по индексам из `src[5]`.

```mermaid
flowchart TD
    subgraph GraphBuilder["1. Построение графа (src/models/*.cpp + src/llama-lsa.cpp)"]
        LSAInp["llm_graph_input_lsa (selected_indices: I32[n_sparse_padded])"]
        FAOp["ggml_flash_attn_ext(ctx, Q, K, V, mask=nullptr, scale)"]
        SetIdx["ggml_flash_attn_ext_set_sparse_idx(FAOp, selected_indices) -> op->src[5]"]
        LSAInp --> SetIdx
        FAOp --> SetIdx
    end

    subgraph MetalBackend["2A. Бэкенд Apple Metal (ggml-metal)"]
        MCheck["has_direct_idx = (op->src[5] != NULL)"]
        MBind["Привязка bid_idx = get_buffer_id(op->src[5]) в слот 8"]
        MShader["fa_vec_common.metal: чтение i11 = sparse_idx[kb*32 + col]"]
        MCheck --> MBind --> MShader
    end

    subgraph CUDABackend["2B. Бэкенд NVIDIA CUDA (ggml-cuda)"]
        CCheck["has_direct_idx = (dst->src[5] != nullptr)"]
        CVec["Декодинг (Q->ne[1] <= 2): fattn-vec.cuh с прямым чтением src[5]"]
        CMMA["Батч/GQA (Q->ne[1] > 2 или GQA > 4): fattn-mma-f16.cuh с передачей src[5] вместо compact_mask"]
        CCheck --> CVec
        CCheck --> CMMA
    end

    SetIdx --> MetalBackend
    SetIdx --> CUDABackend
```

---

## 2. Единый контракт оператора `GGML_OP_FLASH_ATTN_EXT` для разреженной выборки

Чтобы один и тот же код модели (например, `granite.cpp`, `qwen35moe.cpp`, `llama.cpp`) одинаково работал и на Metal, и на CUDA, фиксируется следующий контракт `op->src[5]`:

1. **Тип и форма тензора `src[5]` (`selected_indices`)**:
   - Тип: `GGML_TYPE_I32`.
   - Размерность: 1D-тензор длины `n_sparse_padded = GGML_PAD(n_sparse, 64)` (выравнивание кратно 64 одновременно удовлетворяет шагу `NCPSG = 32` в Metal и `nbatch_fa = 64` в CUDA Tensor Core MMA).
   - Значения: валидные индексы строк KV-кэша в возрастающем порядке $[0 \dots \text{cur\_pos}]$, а неиспользуемый хвост от `n_sparse` до `n_sparse_padded` заполнен значением `-1`.
2. **Параметры `op_params`**:
   - `op_params[0]` (`float`): `scale`
   - `op_params[1]` (`float`): `max_bias`
   - `op_params[2]` (`float`): `logit_softcap`
   - `op_params[4]` (`int32_t`): `n_kv_max_sparse = n_sparse` (устанавливается функцией `ggml_flash_attn_ext_set_sparse_idx`).

---

## 3. Реализация в бэкенде Apple Metal (`ggml-metal`)

В бэкенде Metal поддержка прямых индексов `op->src[5]` строится вокруг векторизованного конвейера `flash_attn_ext_vec`:

### 3.1. Хост-диспетчер (`ggml/src/ggml-metal/ggml-metal-ops.cpp`)
1. **Отключение лишней аллокации workspace (`ggml_metal_op_flash_attn_ext_extra_idx`)**:
   - Если `op->src[5] != NULL`, функция возвращает `0` байт, так как список индексов уже выделен во входном тензоре графа.
2. **Пропуск прохода компиляции маски (`has_direct_idx`)**:
   - В `ggml_metal_op_flash_attn_ext`:
     ```cpp
     const bool has_direct_idx = op->src[5] != NULL;
     ggml_metal_buffer_id bid_idx = has_direct_idx ? ggml_metal_get_buffer_id(op->src[5]) : bid_kv_f16;
     ```
   - При `use_sparse && has_direct_idx` полностью пропускается запуск вспомогательного шейдера `flash_attn_ext_vec_idx` (который сканировал FP16-маску).
   - Буфер `bid_idx` напрямую биндится в индекс `8` энкодера:
     ```cpp
     ggml_metal_encoder_set_buffer(enc, use_sparse ? bid_idx : bid_src0, 8);
     ```

### 3.2. Шейдер Metal (`ggml/src/ggml-metal/shaders/fa_vec_common.metal`)
1. В начале каждого тайла `kb` потоки simd-группы коалесцентно загружают 32 индекса из `sparse_idx` в `threadgroup int shared_idx[NSG * 32]`.
2. При итерации по строкам кэша:
   - Если `i11 = shared_idx[col] < 0`, поток принудительно выставляет `score = -INFINITY` и пропускает чтение глобальной памяти `k` и `v`.
   - Иначе вычисляет физическое смещение `k_ptr = k + i11 * args.nb11` и `v_ptr = v + i11 * args.nb21`, деквантуя `Q4_0 / Q4_K / Q8_0 / F16` на лету в регистрах.

---

## 4. Реализация в бэкенде NVIDIA CUDA (`ggml-cuda`)

В `ggml-cuda` (в отличие от Metal) есть два семейства ядер Flash Attention, которые выбираются в `ggml_cuda_get_best_fattn_kernel` (`ggml/src/ggml-cuda/fattn.cu`):
- **Путь 1 (`BEST_FATTN_KERNEL_VEC` в `fattn-vec.cuh`)**: используется для одиночного декодирования (`Q->ne[1] <= 2`), поддерживает прямое чтение квантованных `K/V` (`Q4_0`, `Q8_0`, `F16` и др.) без распаковки всего кэша в FP16.
- **Путь 2 (`BEST_FATTN_KERNEL_MMA_F16` в `fattn-mma-f16.cuh`)**: используется на Turing/Ampere/Ada/Hopper/Blackwell при высоком коэффициенте GQA (`gqa_ratio > 4`) или батчах.

Для полноценной работы Fused D-LSA на CUDA необходимо поддержать `dst->src[5]` в обоих путях:

### 4.1. Критическое правило для CUDA: запрет полной деквантизации KV-кэша при разреженном декодинге
В штатном `ggml-cuda` (`fattn-common.cuh`, `launch_fattn`) для MMA-ядра флаги `need_f16_K = true` и `need_f16_V = true` вызывают `to_fp16_cuda` на **весь** тензор `K` и `V` перед запуском ядра внимания! Если контекст равен 64K, а `K` хранится в `Q8_0`, то полная конвертация 64K строк в FP16 на каждом токене уничтожит всё ускорение D-LSA.
**Решение:**
- При `dst->src[5] != nullptr` и `Q->ne[1] == 1` в `ggml_cuda_get_best_fattn_kernel` (`fattn.cu`) **принудительно выбирать `BEST_FATTN_KERNEL_VEC`**, если `K` или `V` квантованы, либо использовать MMA только когда KV-кэш уже хранится в `GGML_TYPE_F16`.

### 4.2. Доработка векторизованного ядра `ggml/src/ggml-cuda/fattn-vec.cuh`
1. Расширить сигнатуру `flash_attn_ext_vec`, добавив указатель `const int32_t * __restrict__ sparse_idx_ptr`:
   - Если `dst->src[5] != nullptr`, передавать `(const int32_t *) dst->src[5]->data` и число элементов `n_kv_max = ggml_get_op_params_i32(dst, 4)`.
2. В цикле по строкам кэша (`fattn-vec.cuh`, строки `250-377`):
   ```cuda
   const int k_VKQ_max = sparse_idx ? n_sparse_padded : (KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11);
   for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads) {
       for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
           const int local_slot = k_VKQ_0 + threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;
           const int phys_row   = sparse_idx ? (local_slot < k_VKQ_max ? sparse_idx[local_slot] : -1) : local_slot;
           
           float sum = -FLT_MAX / 2.0f;
           if (phys_row >= 0) {
               sum = vec_dot_KQ(K_base + phys_row * nb11, Q_reg[j], Q_i32[j], Q_ds[j]);
               sum = warp_reduce_sum<nthreads_KQ>(sum);
           }
           // Далее штатный онлайн-софтмакс...
       }
       // И аналогично в цикле накопления V:
       const int local_v_slot = k_VKQ_0 + threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);
       const int phys_v_row   = sparse_idx ? (local_v_slot < k_VKQ_max ? sparse_idx[local_v_slot] : -1) : local_v_slot;
       if (phys_v_row >= 0) {
           dequantize_V(V_base + phys_v_row * nb21, tmp, ...);
       }
   }
   ```

### 4.3. Доработка Tensor Core MMA ядра `ggml/src/ggml-cuda/fattn-mma-f16.cuh`
В `fattn-mma-f16.cuh` уже реализован шаблонный параметр `bool use_sparse`, который читает массив `indices` внутри `flash_attn_ext_f16_process_tile`! Сейчас он требует наличия `mask != nullptr` и вызывает `ggml_cuda_flash_attn_ext_compact_mask`.
Что нужно изменить:
1. В `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` (`fattn.cu`):
   ```cpp
   const bool has_direct_idx = dst->src[5] != nullptr;
   return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) &&
       (mask != nullptr || has_direct_idx) && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
       K->ne[1] >= std::max<int64_t>(1024, 2*n_gather);
   ```
2. В `launch_fattn` (`fattn-common.cuh`, строка `1102`):
   ```cpp
   if (use_sparse) {
       const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
       if (dst->src[5] != nullptr) {
           // Прямой путь D-LSA без сканирования маски!
           n_kv_max = dst->src[5]->ne[0];
           KV_max.alloc(size_t(n_kv_max) + 1);
           CUDA_CHECK(cudaMemcpyAsync(KV_max.ptr, dst->src[5]->data, n_kv_max * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream));
           CUDA_CHECK(cudaMemsetAsync(KV_max.ptr + n_kv_max, 0, sizeof(int32_t), main_stream)); // Или запись n_kv_max_query
       } else {
           // Штатный путь через compact_mask
           ...
       }
   }
   ```
3. В `flash_attn_ext_f16` (`fattn-mma-f16.cuh`, строка `1894`):
   Если передан прямой тензор `src[5]`, `sparse_indices` указывает прямо на `(const int *) dst->src[5]->data`, а `kb0_stop` ограничивается `(n_kv_max_query + nbatch_fa - 1) / nbatch_fa`.

---

## 5. Устранение узкого места PCIe на дискретных GPU (CUDA) при синхронизации ключей

> [!WARNING]
> На Apple Silicon (Metal) CPU и GPU разделяют Unified Memory, поэтому чтение `k->data` в `sync_keys_from_kv_cache` работает со скоростью оперативной памяти. На дискретных картах NVIDIA (CUDA) `k->data` находится в `VRAM` (`cudaMalloc`), и прямое разыменование указателя с CPU приведет к `Segmentation Fault`, а поштучный `cudaMemcpy` создаст задержки на шине PCIe.

### Архитектурное решение для CUDA + Metal:
1. **Вариант А (Асинхронное копирование новых строк через `ggml_backend_tensor_get_async`)**:
   - В `sync_keys_from_kv_cache` вместо прямого чтения `const void * k_data` проверяется тип буфера `ggml_backend_buffer_is_host(k->buffer)`.
   - Если буфер находится в Unified Memory / Host Memory (Metal, CPU) — используется прямое zero-copy чтение `k->data` + `Start_tok` смещение.
   - Если буфер находится в дискретной VRAM (CUDA) — вызывается `ggml_backend_tensor_get(k, host_staging_buf.data(), byte_offset_start, byte_size_to_sync)`, который копирует **только новые зафиксированные токены** `n_to_sync = cur_pos - start_tok` (на шаге декодирования это всего 1 токен = $8 \times 128 \times 2 = 2\text{ КБ}$ на слой!).
2. **Вариант Б (Полностью GPU-нативная проекция `K_idx` внутри графа GGML — рекомендуется)**:
   - В `build_attention_layer` добавляется узел матричного умножения на GPU:
     ```cpp
     ggml_tensor * k_flat = ggml_reshape_2d(ctx0, Kcur, n_embd_k_gqa, n_tokens);
     ggml_tensor * k_idx  = ggml_mul_mat(ctx0, layer.lsa_proj_k, k_flat); // [64, n_tokens]
     ```
   - Тогда с GPU на CPU копируется уже сжатый 64-мерный вектор ($64 \times 4 = 256\text{ байт}$ вместо 2 КБ), а проекция выполняется параллельно на Tensor Cores / Metal SIMD!

---

## 6. Унификация Adaptive Compute (Looped FFN + SVD LoRA) под CUDA и Metal

В отличие от разреженного внимания, адаптивные рекуррентные вычисления строятся **исключительно из стандартных примитивов GGML** (`ggml_rms_norm`, `ggml_mul_mat`, `ggml_silu`, `ggml_scale`, `ggml_add`), поэтому они автоматически работают и на Metal, и на CUDA при соблюдении двух правил:

1. **Хранение весов SVD Micro-LoRA ($A, B$) в весовом буфере модели (`VRAM`), а не в `ggml_set_input`**:
   - В текущем прототипе `t_A` и `t_B` создаются через `ggml_set_input` и заполняются в `set_input` с CPU. На CUDA это вызывает 2 лишних `cudaMemcpyAsync` на каждый рекуррентный слой.
   - **Правильная реализация для CUDA + Metal**: загружать тензоры `blk.%d.recurrent_lora_a.weight` и `blk.%d.recurrent_lora_b.weight` один раз при старте модели в `load_arch_tensors` (в постоянный `ggml_backend_buffer` на GPU). Это дает 0 байт трафика CPU$\to$GPU при декодировании и 100% совместимость с `CUDA Graphs`.
2. **Совместимость с `CUDA Graphs` в `ggml-cuda`**:
   - Бэкенд `ggml-cuda` активно использует `cudaGraphExecUpdate` для ускорения декодирования (`n_tokens == 1`).
   - Поскольку `granite_loop_recipe_input::can_reuse` возвращает `true` на протяжении всей генерации ответа (благодаря sticky-кэшу по `seq_id`), граф CUDA компилируется один раз на первом токене и переиспользуется без единой пересборки!

---

## 7. Пошаговый план работ и тестирование

| Шаг | Изменяемые файлы | Описание задачи |
| :--- | :--- | :--- |
| **Этап 1** | `src/llama-lsa.cpp`, `src/llama-lsa.h` | Заменить прямое чтение `k->data` на `ggml_backend_buffer_is_host(k->buffer) ? direct_ptr : ggml_backend_tensor_get(...)` с поддержкой дискретной VRAM. |
| **Этап 2** | `ggml/src/ggml-cuda/fattn-vec.cuh`, `ggml/src/ggml-cuda/fattn.cu` | Добавить чтение `dst->src[5]` (`selected_indices`) в `flash_attn_ext_vec` для прямого разреженного декодинга на CUDA без распаковки KV-кэша в FP16. |
| **Этап 3** | `ggml/src/ggml-cuda/fattn-common.cuh`, `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | Подключить `dst->src[5]` к MMA-пути `launch_fattn` в обход `ggml_cuda_flash_attn_ext_compact_mask`. |
| **Этап 4** | `src/models/granite.cpp`, `src/models/qwen35moe.cpp` | Перевести веса SVD Micro-LoRA ($A, B$) из динамических `ggml_set_input` в постоянные GPU-тензоры модели для сохранения `CUDA Graph` capture. |
| **Этап 5** | `tests/test-backend-ops.cpp` | Добавить автотест `FLASH_ATTN_EXT (sparse_idx src[5])`, сверяющий результаты CPU, Metal и CUDA с точностью до $10^{-3}$. |
