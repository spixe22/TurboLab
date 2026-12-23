# Real-World Task Benchmarks (Post-Merge `033c01468`)

Synthetic perplexity and needle tests do not prove that a quantized or sparse KV engine still writes working code. To measure real-world task-solving fidelity on the freshly merged [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) fork (`merge/turboquant-lsa-sgf`, commit `033c01468`), we evaluated **all 4 modes** on two execution-verified coding benchmarks:

1. **HumanEval (`openai/openai_humaneval`, 25 tasks):** Python function synthesis verified by executing official unit tests (`pass@1`).
2. **CRUXEval-O (`cruxeval-org/cruxeval`, 25 tasks):** Exact Python execution output prediction (`pass@1`).

![Real-World Task Quality on RTX 5080](../assets/realworld-eval-rtx5080.png)

---

## Summary Table (NVIDIA GeForce RTX 5080, 16 GB)

- **Model:** `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` (`-ngl 99 -fa on --reasoning-budget 0`, `temperature=0.0`)
- **Total Runs:** 200 execution-verified completions (50 tasks × 4 modes)
- **Raw JSON:** [`benchmarks/realworld_rtx5080_qwen38_27b.json`](../benchmarks/realworld_rtx5080_qwen38_27b.json)

| Mode | Virtual Context | Live VRAM | HumanEval Pass@1 | CRUXEval-O Pass@1 | Decode (HumanEval) | Decode (CRUXEval) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`FP16` KV, Dense)** | `16,384` | `12,511 MiB` | **24/25 (96.0%)** | **17/25 (68.0%)** | `64.0 t/s` | `63.5 t/s` |
| **Mode 1: Hadamard + `Q4_0` KV** | `32,768` | `12,201 MiB` | **24/25 (96.0%)** | **16/25 (64.0%)** | `63.5 t/s` | `63.1 t/s` |
| **Mode 2: D-LSA Sparse + `Q4_0` KV** | `32,768` | `12,201 MiB` | **24/25 (96.0%)** | **16/25 (64.0%)** | `55.0 t/s` | `26.3 t/s` |
| **Mode 3: SGF Orbital + `Q4_0` KV** | **`262,144`** | **`11,505 MiB`** | **24/25 (96.0%)** | **16/25 (64.0%)** | `62.3 t/s` | `61.8 t/s` |

---

## Key Engineering Findings

1. **Zero HumanEval degradation across every mode (`96.0%` = 24/25):**
   Hadamard `Q4_0`, D-LSA (`qwen_lsa.gguf`), and SGF Orbital (`-c 262144`) all preserve exact code synthesis fidelity on real Python unit tests.
2. **Zero extra CRUXEval loss from D-LSA or SGF:**
   Moving from `FP16` to `Q4_0` KV shifts CRUXEval-O by 1 task (`17/25 -> 16/25`). Enabling D-LSA or SGF on top of `Q4_0` introduces **0 additional regressions** (`16/25` identically).
3. **Honest tradeoff on short prompts (D-LSA):**
   On very short prompts (~150 tokens in CRUXEval), D-LSA's per-turn query projection/routing adds noticeable overhead (`26.3 t/s` vs `63.1 t/s`). D-LSA should be reserved for genuinely long contexts (`32k–128k+`), whereas **Hadamard + `Q4_0`** is the optimal daily driver.
4. **SGF VRAM efficiency:**
   Even configured for a **`262,144`-token** context window, SGF Orbital uses **`11,505 MiB`** — **1.0 GiB less VRAM** than a `16k` FP16 baseline — while running at **`62.3 tok/s`** decode.

---

## How to Reproduce

```bash
python3 benchmarks/run_realworld_eval.py \
  --server-bin llama.cpp/build/bin/llama-server \
  --model models/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf \
  --sidecar models/qwen_lsa.gguf \
  --n-humaneval 25 --n-cruxeval 25 \
  --out benchmarks/realworld_rtx5080_qwen38_27b.json
```
