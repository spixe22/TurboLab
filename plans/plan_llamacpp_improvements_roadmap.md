# План 3: План внедрения улучшений и оптимизаций в текущую кодовую базу `llama.cpp`

> [!IMPORTANT]
> Данный документ полностью самодостаточен и описывает конкретный инженерный план доработки текущей реализации в репозитории `llama.cpp` (файлы `src/llama-lsa.h`, `src/llama-lsa.cpp`, `src/models/granite.cpp`, `scripts/train_lsa_projectors_v2.py`). Задачи ранжированы по приоритету и отдаче (ROI).
> - **Оригинальная работа по Latent Sparse Attention**: [Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention).
> - **Подробная статья по обучению мапперов D-LSA**: см. [guide_training_dlsa_mappers.md](plans/guide_training_dlsa_mappers.md).

---

## 1. Сводная карта улучшений

```mermaid
flowchart LR
    P1["Приоритет 1: Query-Aware скоринг q_idx_64 в D-LSA"] --> P2["Приоритет 2: Zero-Alloc select_indices + Линейное слияние"]
    P2 --> P3["Приоритет 3: Инкрементальный Chunked-Prefill Sync"]
    P3 --> P4["Приоритет 4: Привязка кэша D-LSA к seq_id и truncate()"]
    P4 --> P5["Приоритет 5: KL-дистилляция Recurrent LoRA для авторегрессии"]
```

| Приоритет | Улучшение | Затрагиваемые файлы | Ожидаемый эффект |
| :---: | :--- | :--- | :--- |
| **P1** | **Активация Query-Aware скоринга центроидов (`q_idx_64`)** | `src/llama-lsa.h`, `src/llama-lsa.cpp`, `src/models/granite.cpp` | Использование обученных матриц `lsa_proj_q.weight` для точного семантического поиска далеких корзин на 16K–128K |
| **P2** | **Zero-Alloc `select_indices` и отказ от `std::sort`** | `src/llama-lsa.h`, `src/llama-lsa.cpp` | 0 вызовов `malloc/free` при декодировании каждого токена, снижение CPU-латентности `set_input` в 3–4 раза |
| **P3** | **Инкрементальная синхронизация ключей на этапе Prefill** | `src/models/granite.cpp`, `src/llama-lsa.cpp` | Устранение паузы перед первым токеном (TTFT spike) на промптах 32K–64K |
| **P4** | **Поддержка `seq_id` и `truncate(pos)` для кэша D-LSA** | `src/llama-lsa.h`, `src/llama-lsa.cpp` | Полная совместимость с `--cache-prompt` и многослотовым режимом в `llama-server` |
| **P5** | **Авторегрессионная KL-дистилляция Recurrent Micro-LoRA** | `scripts/train_recurrent_lora_granite.py`, `src/models/granite.cpp` | Устранение `# TODO pass` дрейфа при `LLAMA_LOOP_LAYERS=auto` на генерации кода HumanEval |

---

## 2. Детальная спецификация каждого улучшения

### Приоритет 1: Активация Query-Aware скоринга центроидов (`q_idx_64`)

#### Проблема в текущем коде:
В файле `src/llama-lsa.cpp` (строки `634–640`) метод `llm_graph_input_lsa::set_input` вызывает:
```cpp
lsa_cache->select_indices(il, pos, nullptr, out, n_sparse);
```
Передача `nullptr` вместо `q_idx_64` приводит к тому, что `select_indices` идет по ветке `else` (строка `472`) и просто берет последние видимые корзины (`(n_visible_buckets - 1) - bi`), игнорируя обученные нами матрицы запросов `blk.%d.lsa_proj_q.weight`! Вектор `Qcur` в момент вызова `set_input` еще не вычислен (так как `set_input` вызывается перед запуском `ggml_cgraph` на GPU).

#### Как реализовать правильно:
1. **Использование последнего синхронизированного вектора состояния / ключа как прокси-запроса (Zero-Latency CPU Path)**:
   На шаге декодирования токена в позиции `pos` ключ предыдущего токена `pos - 1` уже синхронизирован в `sync_keys_from_kv_cache`. Сохраняя последний латентный вектор (или скользящее среднее последних 4 токенов окна) в `lc.last_q_proxy[64]` и проецируя его через кросс-матрицу $W_{k \to q} = W_k^+ W_q \in \mathbb{R}^{64 \times 64}$, мы можем мгновенно передавать валидный вектор `q_idx_64` в `set_input`:
   ```cpp
   // В sync_keys_from_kv_cache обновляется lc.last_q_idx[64]
   // В llm_graph_input_lsa::set_input:
   const float * q_vec = lsa_cache->caches[il].has_last_q ? lsa_cache->caches[il].last_q_idx : nullptr;
   lsa_cache->select_indices(il, pos, q_vec, out, n_sparse);
   ```
2. **Точный асинхронный путь с одношаговым буфером `Qcur` из предыдущего токена**:
   Поскольку соседние токены при генерации имеют высокую косинусную близость запросов ($\cos(q_t, q_{t-1}) > 0.85$), добавление в граф маленького выходного узла `q_idx = ggml_mul_mat(ctx0, lsa_proj_q, q_grouped)` (размером всего 64 `float` = 256 байт на слой) позволяет на шаге $t$ читать готовый `q_idx` с шага $t-1$ без единой синхронизации конвейера GPU.

---

### Приоритет 2: Zero-Alloc `select_indices` и отказ от `std::sort`

#### Проблема в текущем коде:
В `src/llama-lsa.cpp` (строки `434–518`) на каждом слое (40 раз за токен!) создаются динамические векторы в куче:
- `std::vector<int32_t> bucket_tokens;`
- `std::vector<uint32_t> bucket_order(n_visible_buckets);`
- `std::vector<float> scores(n_visible_buckets);`
- `std::vector<int32_t> J;`
Затем вызываются `std::sort(J.begin(), J.end())` и `std::unique`. На 40 слоях это 160 аллокаций/деаллокаций в куче и 40 полных сортировок массивов по 1100 элементов на каждый токен декодирования.

#### Как реализовать правильно:
1. В структуру `llama_lsa_layer_cache` (`src/llama-lsa.h`) добавить предвыделенные рабочие буферы:
   ```cpp
   struct llama_lsa_layer_cache {
       ...
       std::vector<float>    scratch_scores;
       std::vector<uint32_t> scratch_bucket_order;
       std::vector<int32_t>  scratch_bucket_tokens;
   };
   ```
2. Заменить `std::sort(J.begin(), J.end())` на **прямую сборку в `out_indices` без промежуточного вектора `J`**:
   - Токены внутри каждой корзины `members[b]` при кластеризации Уорда сортировать один раз при закрытии блока (`check_and_cluster_block`).
   - Поскольку `sinks` ($0 \dots 3$) и `window` ($W_{\text{start}} \dots \text{query\_pos}$) **уже строго упорядочены** и не пересекаются с диапазоном корзин $[4, W_{\text{start}})$, достаточно отсортировать только `scratch_bucket_tokens` и записать все три сегмента подряд напрямую в `out_indices`:

```cpp
uint32_t ptr = 0;
// 1. Sinks: [0 .. sink_end)
for (int32_t s = 0; s < sink_end && ptr < max_indices; ++s) {
    out_indices[ptr++] = s;
}
// 2. Bucket tokens (в диапазоне [sink_end, window_start)):
std::sort(lc.scratch_bucket_tokens.begin(), lc.scratch_bucket_tokens.end());
for (int32_t tok : lc.scratch_bucket_tokens) {
    if (ptr >= max_indices) break;
    out_indices[ptr++] = tok;
}
// 3. Window tokens: [window_start .. query_pos]
for (int32_t w = std::max(sink_end, window_start); w <= query_pos && ptr < max_indices; ++w) {
    out_indices[ptr++] = w;
}
```

---

### Приоритет 3: Инкрементальная синхронизация ключей на этапе Chunked Prefill

#### Проблема в текущем коде:
В `src/models/granite.cpp` (строки `645–653`):
```cpp
if (cur_pos == 0) {
    cparams.lsa_cache->caches[il].clear();
} else if (n_tokens == 1 && cur_pos > 0) {
    ...
    cparams.lsa_cache->sync_keys_from_kv_cache(il, k->data, k->type, (uint32_t) cur_pos, ...);
}
```
Пока идет обработка длинного промпта батчами по `n_ubatch = 512` (`n_tokens > 1`), `sync_keys_from_kv_cache` не вызывается. Когда начинается генерация первого токена (`n_tokens == 1, cur_pos = 32768`), первый токен синхронно ждет проекции и кластеризации всех 32 768 ключей.

#### Как реализовать правильно:
Убрать условие `n_tokens == 1` из блока синхронизации:
Когда строится граф для очередного батча промпта (например, `cur_pos = 512, n_tokens = 512`), предыдущий батч токенов `[0 ... 511]` **уже вычислен и зафиксирован в KV-кэше** на предыдущем шаге `decode`:
```cpp
if (cur_pos == 0) {
    cparams.lsa_cache->caches[il].clear();
} else if (cur_pos > 0) {
    const auto * mctx_cur = inp_attn->mctx;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    // Синхронизируем строго зафиксированные токены [start_tok ... cur_pos - 1]
    cparams.lsa_cache->sync_keys_from_kv_cache(
        il, k->data, k->type, (uint32_t) cur_pos,
        (uint32_t) hparams.n_head_kv(il), (uint32_t) n_embd_head);
}
```
Тогда на каждом чанке prefill (по 512 токенов) CPU за ~1.5 мс параллельно через `cblas_sgemm` проецирует и кластеризует ровно один закрытый блок (512 ключей), и к моменту генерации первого токена индексатор уже готов на 100%!

---

### Приоритет 4: Поддержка `truncate(n_keep)` и совместимость с кэшем промптов `llama-server`

#### Проблема в текущем коде:
В `src/llama-lsa.cpp` (строки `537–541`) при уменьшении длины контекста делается полный сброс:
```cpp
uint32_t start_tok = lc.n_blocks_clustered * hparams.n_cluster + (uint32_t) lc.unfinalized_positions.size();
if (start_tok > n_kv) {
    lc.clear();
    start_tok = 0;
}
```
Если в `llama-server` включен `--cache-prompt` и новый запрос разделяет общий системный промпт длиной 2048 токенов с предыдущим запросом (который дошел до 2500 токенов), то при старте нового запроса с `cur_pos = 2048` условие `start_tok (2500) > n_kv (2048)` вызывает полный `lc.clear()` и пересчитывает все 2048 ключей заново.

#### Как реализовать правильно:
Добавить метод `llama_lsa_layer_cache::truncate(uint32_t n_keep)`:
1. Вычислить число полных блоков, которые остаются неизменными: `keep_blocks = n_keep / hparams.n_cluster`.
2. Если `keep_blocks < lc.n_blocks_clustered`:
   - Обрезать `lc.n_blocks_clustered = keep_blocks`.
   - Обрезать `lc.all_centroids.resize(keep_blocks * 64 * 64)`.
   - Обрезать `lc.bucket_ptrs.resize(keep_blocks * 64 + 1)`.
   - Обрезать `lc.bucket_indices.resize(lc.bucket_ptrs.back())`.
3. Очистить `lc.unfinalized_positions.clear()` и `lc.unfinalized_k_idx.clear()` (так как незакрытый хвост $< 512$ токенов пересчитывается за микросекунды в `sync_keys_from_kv_cache`).

---

### Приоритет 5: Авторегрессионная KL-дистилляция Recurrent Micro-LoRA и разделение Prefill / Decode рецептов

#### Проблема в текущем коде:
Аналитический SVD-адаптер в `scripts/train_recurrent_lora_granite.py` подавляет рост нормы вектора на рекуррентных слоях, но не компенсирует фазовый поворот скрытого пространства на слое $L_0$ модели `TwIL-8B`, что при свободной генерации кода с `LLAMA_LOOP_LAYERS=auto` приводит к генерации шаблонных заглушек.

#### Как реализовать правильно:
1. В `src/models/granite.cpp` (метод `classify_granite_loop_recipe`) разделить поведение на фазу **Prefill** (`ubatch.n_tokens > 1`) и фазу **Decode** (`ubatch.n_tokens == 1`):
   - На фазе **Prefill** (чтение условия задачи и построение KV-кэша) включать полный рецепт `[L0:1:0.10, L39:1:0.12]`, который дает доказанное снижение перплексии на **-10.43%**.
   - На фазе **Decode** (пошаговая авторегрессия) отключать ранний слой $L_0$ (оставляя `0 loops` или только финальный регуляризатор $L_{39}$ с $\alpha = 0.06$), чтобы исключить авторегрессионный дрейф.
2. В `scripts/train_recurrent_lora_granite.py` добавить 100 шагов дистилляции матриц $A, B \in \mathbb{R}^{4 \times 4096}$ по KL-дивергенции выходных логитов:
   $$\mathcal{L}(A, B) = D_{\text{KL}}\left(P_{\text{ref}}(y_t | x_{\le t}) \,\|\, P_{\text{loop}}(y_t | x_{\le t}; A, B)\right) + \gamma \|h_{\text{loop}} - h_{\text{ref}}\|_2^2$$

---

## 3. Порядок выполнения и верификации

1. **Шаг 1 (P2 + P3)**: Модифицировать `src/llama-lsa.h`, `src/llama-lsa.cpp` и `src/models/granite.cpp` для Zero-Alloc выборки и инкрементальной синхронизации на этапе prefill.
2. **Шаг 2 (P1)**: Передать вектор запроса `q_idx_64` в `select_indices` и замерить перплексию на `SWE-bench Hold-out` и `Needle-in-a-Haystack`.
3. **Шаг 3 (P4)**: Внедрить `truncate(n_keep)` и проверить `llama-server` с включенным `--cache-prompt` на 25 задачах HumanEval подряд.
4. **Шаг 4 (P5)**: Разделить рецепты Prefill/Decode в `src/models/granite.cpp` и обновить `config/recurrent_lora_granite_8b.bin`, проверив сохранение 68.0%+ Pass@1 на HumanEval при `LLAMA_LOOP_LAYERS=auto`.
