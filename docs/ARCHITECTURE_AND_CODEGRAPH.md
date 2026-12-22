# Архитектура репозитория `lsa-complext` и карта графа кода (CodeGraph)

## 1. Назначение и верхнеуровневая структура репозитория

Репозиторий [lsa-complext](.) — исследовательско-инженерный стенд для длинноконтекстного разреженного внимания (**Distilled Latent Sparse Attention, D-LSA**), Hadamard-квантования KV-кэша (на базе форка `Anbeeld/beellama.cpp v0.5.0`) и адаптивных рекуррентных вычислений (Middle-Cycle FFN Looping / Recurrent Micro-LoRA).

| Директория / Файл | Назначение | Ключевые артефакты |
| --- | --- | --- |
| [llama.cpp/](llama.cpp/docs/lsa.md) | Форк `beellama.cpp v0.5.0` (ветка `feat/beellama-lsa`) с интегрированным D-LSA под CUDA, Metal и CPU | `src/llama-lsa.{h,cpp}`, `ggml-cuda/fattn*`, `ggml-metal/*`, `tools/lsa-eval/`, `tests/test-lsa.cpp` |
| [trainer/](trainer/README.md) | Python/PyTorch-инструментарий дистилляции проекторов $W_q, W_k$, конвертации `.pt` и бенчмарков | `train_mappers.py`, `run_toy_example.py`, `eval_{humaneval,mbpp,bigcodebench,cruxeval}.py`, `train_*recurrent*.py` |
| [scripts/rtx5080_zen5/](scripts/rtx5080_zen5/build_rtx5080_zen5.sh) | Скрипты сборки, деплоя на `192.0.2.10` (RTX 5080 + Ryzen 9800X3D) и запуска профилей | `build_rtx5080_zen5.sh`, `deploy_to_5080.sh`, `run_qwen38_27b_128k.sh`, `run_moe_hybrid_zen5.sh`, `benchmark_rtx5080_suite.sh` |
| [models/](models) | Базовые веса и GGUF/PyTorch сайдкары мапперов | `Qwen3.8-27B-UD-Q4_K_M.gguf` (15 ГБ), `qwen_lsa.gguf` (3 МБ, из `qwen38_27b__...pt`), тестовые заглушки `qwen35moe_lsa.gguf` / `gemma4_lsa.gguf` |
| [plans/](plans/plan_llamacpp_cuda_metal.md) | Ранние проектные документы по CUDA/Metal, обучению мапперов и дорожной карте | `guide_training_dlsa_mappers.md`, `plan_llamacpp_cuda_metal.md`, `plan_llamacpp_improvements_roadmap.md` |
| [DECISIONS.md](DECISIONS.md) | Архитектурный журнал решений (Цель / Решение / Критика / План) | Бенчмарки, аудит эмерджентных свойств |

---

## 2. Индексация CodeGraph и настройка MCP

Репозиторий проиндексирован локальным графовым движком `@colbymchenry/codegraph` (`v1.6.4`, Tree-sitter + встроенный `node:sqlite` WAL) с конфигурацией исключений [.codegraphignore](.codegraphignore) и глобальным MCP-подключением в `~/.gemini/config/mcp_config.json`:

- **Покрытие индекса**: `3 235` файлов (`1 625` C++, `412` Python, `253` C и др.), `67 258` символьных узлов, `235 358` направленных рёбер вызовов/импортов/ссылок (`249 МБ` SQLite WAL в `.codegraph/codegraph.db`).
- **Полезные команды для навигации**:
  ```bash
  codegraph status .
  codegraph callers select_indices
  codegraph impact sync_keys_from_kv_tensor
  codegraph callers ggml_flash_attn_ext_set_sparse_idx
  codegraph sync .
  ```

---

## 3. Граф вызовов и сквозной поток данных D-LSA (по данным CodeGraph)

```mermaid
flowchart TD
    CTX["llama_context::llama_context (llama-context.cpp)"] -->|"load_from_gguf()"| CACHE["llama_lsa_bucket_cache (llama-lsa.h)"]
    MODELS["qwen35 / qwen35moe / gemma4 / granite build_layer_attn"] -->|"1. build_q_tail_capture(Qcur)"| QTAIL["res->t_lsa_q_tails (pre-Hadamard Q tail)"]
    MODELS -->|"2. add_input(llm_graph_input_lsa)"| INP["llm_graph_input_lsa::set_input (llama-lsa.cpp)"]
    MODELS -->|"3. ggml_flash_attn_ext_set_sparse_idx(cur, src[5])"| FA["GGML_OP_FLASH_ATTN_EXT (ggml.c)"]

    INP -->|"every 512 tok (< window_start)"| SYNC["sync_keys_from_kv_tensor -> sync_keys_from_kv_cache"]
    SYNC -->|"k_rot_dim > 0"| FWHT["llama_lsa_fwht_block_inplace"]
    SYNC --> WARD["add_key_vector -> check_and_cluster_block (Ward HAC)"]
    INP -->|"last_q_idx[64]"| SEL["select_indices (Zero-Alloc 3-interval merge)"]

    FA --> CUDA_VEC["CUDA: fattn-vec.cuh (Q->ne[1] <= 2, all KV quants)"]
    FA --> CUDA_MMA["CUDA: fattn-mma-f16.cuh (Tensor Core MMA)"]
    FA --> METAL["Metal: fa_vec_common.metal (has_direct_idx)"]
    FA --> CPU["CPU: ggml-cpu/ops.cpp (kv_rows)"]

    QTAIL -->|"after graph_compute in llama_context::decode"| UPD["update_query_from_q_tail -> last_q_idx[64]"]
    UPD -.->|"next decode step"| INP
```

### Поддерживаемые архитектуры моделей

По графу вызовов `ggml_flash_attn_ext_set_sparse_idx`, D-LSA интегрирован ровно в 4 модельных графа:
1. [qwen35.cpp](llama.cpp/src/models/qwen35.cpp) — плотный гибрид `Qwen3.5` / `Qwen3.8-27B` (48 Gated DeltaNet + 16 глобальных Full-Attn слоёв `il = 3, 7, ..., 63`).
2. [qwen35moe.cpp](llama.cpp/src/models/qwen35moe.cpp) — MoE-гибрид `Qwen3.5-35B-A3B` / `122B-A10B` (10+ глобальных Full-Attn слоёв).
3. [gemma4.cpp](llama.cpp/src/models/gemma4.cpp) — `Gemma 4` (глобальные не-SWA слои `!hparams.is_swa(il)`).
4. [granite.cpp](llama.cpp/src/models/granite.cpp) — `Granite` (все слои внимания + Adaptive Compute FFN Looping).
