# Real-World Task Benchmarks (Post-Merge `033c01468`)

Synthetic perplexity and needle tests do not prove that a quantized or sparse KV engine still writes working code. To measure real-world task-solving fidelity on the freshly merged [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) fork (`merge/turboquant-lsa-sgf`, commit `033c01468`), we evaluated **all 4 modes** on two execution-verified coding benchmarks:

1. **HumanEval (`openai/openai_humaneval`, 25 tasks):** Python function synthesis verified by executing official unit tests (`pass@1`).
2. **CRUXEval-O (`cruxeval-org/cruxeval`, 25 tasks):** Exact Python execution output prediction (`pass@1`).

![Real-World Task Quality on RTX 5080](../assets/realworld-eval-rtx5080.png)

---

## Summary Table (NVIDIA GeForce RTX 5080, 16 GB)

- **Model:** `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` (`11.22 GiB` weights, `16` full-attention KV layers, `-ngl 99 -fa on --reasoning-budget 0`, `temperature=0.0`)
- **Unified 262k Memory Target:** All 4 modes are compared against the same **262,144-token** context budget on a 16 GB RTX 5080, separating **Context Memory (KV cache only)** from total VRAM.
- **Coding Accuracy:** All 4 modes solved the **exact same 50 prompts** (25 HumanEval + 25 CRUXEval-O, 200 total execution-verified runs).
- **Raw JSON:** [`benchmarks/realworld_rtx5080_qwen38_27b.json`](../benchmarks/realworld_rtx5080_qwen38_27b.json)

| Mode (Target: 262k Context) | Context Memory (KV Only @ 262k) | Total VRAM @ 262k | Fits 16 GB RTX 5080? | HumanEval Pass@1 | CRUXEval-O Pass@1 | Decode Speed (HumanEval) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`FP16` KV, Dense)** | `16.00 GiB` | `27.22 GiB` | **OOM (+11.2 GiB over)** | **24/25 (96.0%)** | **17/25 (68.0%)** | `64.0 tok/s` |
| **Mode 1: Hadamard + `Q4_0` KV** | `4.50 GiB` (**3.56x smaller**) | `15.72 GiB` (+graph) | **Edge / OOM risk** | **24/25 (96.0%)** | **16/25 (64.0%)** | `63.5 tok/s` |
| **Mode 2: D-LSA Sparse + `Q4_0` KV** | `4.55 GiB` (+sidecar) | `15.77 GiB` (+graph) | **Edge / OOM risk** | **24/25 (96.0%)** | **16/25 (64.0%)** | `55.0 tok/s` |
| **Mode 3: SGF Orbital (`768` cells)** | **`0.01 GiB` (`13.5 MiB`)** | **`11.24 GiB`** | **FITS (+4.76 GiB free)** | **24/25 (96.0%)** | **16/25 (64.0%)** | `62.3 tok/s` |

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
