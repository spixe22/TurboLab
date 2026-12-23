# TurboLab

> [!NOTE]
> **Experimental Research Lab:** TurboLab is an open, hands-on research playground for testing extreme long-context LLM inference techniques on consumer GPUs (16 GB VRAM). Features range from **production-ready** (Hadamard + `q4_0` KV) to **verified research** (D-LSA at 128k) and **early experimental** (SGF fixed-memory KV).

**Run big local LLMs (27B–35B+) at massive context lengths (64k–256k+) on a single consumer GPU (16 GB VRAM) — without running out of memory or losing speed.**

![TurboLab Walkthrough](assets/turbolab-demo.gif)

---

## Why TurboLab Exists

When you load a 27B model onto a 16 GB GPU (like an RTX 5080 or RTX 4080), the weights alone take ~11 GB. The moment you feed a long document, codebase, or multi-hour chat, the **KV cache** explodes in memory and inference either crashes with OOM or slows to a crawl.

**TurboLab** is an experimental research lab built around a custom [`llama.cpp`](https://github.com/spixe22/llama.cpp) submodule (`merge/turboquant-lsa-sgf`). Instead of forcing one tradeoff on every workload, it gives you **three ready-to-use modes** plus training tools so you can pick the exact balance of speed, memory, and context length you need.

---

## Which Mode Should I Use?

```mermaid
flowchart LR
    Start(["Your Goal on a 16 GB GPU"]) --> Q1{"How long is your context?"}
    Q1 -->|"Up to ~32k–64k<br/>(Daily coding / chat)"| M1["Mode 1: Hadamard + Q4_0 KV<br/>99% speed · 3.5x less KV · 0 extra files"]
    Q1 -->|"64k–128k+<br/>(Whole repos, fast decode)"| M2["Mode 2: D-LSA Sparse Attention<br/>+78% faster decode · trained sidecar"]
    Q1 -->|"256k–4M<br/>(Massive logs / strict VRAM cap)"| M3["Mode 3: SGF Fixed-Memory KV<br/>167 MiB fixed KV · 40x+ compression"]
```

| Mode | Best For | Memory Saved | Speed Impact | Extra Files Needed |
| :--- | :--- | :---: | :---: | :---: |
| **1. Hadamard + `q4_0` KV** *(Recommended default)* | Everyday coding, chat, RAG up to 64k | **3.5× smaller KV** | **−0.9% decode** (practically free) | None |
| **2. D-LSA Sparse Attention** | 64k–128k codebases & long docs | **62.5× sparser attention** (1.6% KV at 128k) | **88.8% far-copy Top-1** (`PPL 1.22`), **+35% to +78% faster decode** | Tiny `.gguf` sidecar (`~1–30 MB`) |
| **3. SGF Fixed-Memory (`--sgf`)** *(Experimental)* | 256k–4M context on strict 16 GB VRAM | **Fixed ~167 MiB KV** (40×+ compression) | Prefill ~3.5× slower; decode stays fast (~62 t/s) | None |

---

## Measured Results on NVIDIA RTX 5080 (16 GB)

![Measured Performance on RTX 5080](assets/rtx5080-benchmarks.png)

> All numbers above were measured directly on an **NVIDIA GeForce RTX 5080 (16 GB)** running `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` (10.95 GiB, `-ngl 99`, FlashAttention ON).

| Experiment | Context | Baseline (Before) | TurboLab (After) | Maturity |
| :--- | :---: | :--- | :--- | :---: |
| **Hadamard + `q4_0` KV** | 2k–128k | `f16`: 19.0 GB VRAM (OOM @ 128k), `q4_0` no-rot MSE `0.0656` | **13.2 GB VRAM**, **4.2× lower outlier MSE** (`0.0156`), **−0.3% speed overhead** (`2589 / 64.0 t/s`) | Ready |
| **D-LSA (`top_k=2048`)** | **128k** | StreamingLLM (1.6% KV): 123k-back copy PPL `7.47`, Top-1 `61.3%` | **PPL `1.22`**, **Top-1 `88.8%` (+27.5 pp)**, **KL −84.6%** (62.5× sparse) | Verified |
| **SGF (`--sgf-orbital`)** | **31.3k** | Equal-memory sliding window (`167 MiB` KV): **0/3 (0%)** recall | **3/3 (100%)** passkey / 2-hop / multi-turn recall in **167 MiB** (40.8× compression) | Experimental |
| **TurboQuant (`turbo3`/`turbo4`)** | 2k | `q4_0` (`4.5 b/v`) | `3.5 / 4.25 b/v`, currently **−71% to −79% prefill** on CUDA due to CPU WHT fallback | Research |

---

## Open Research & Roadmap

- **CUDA `GGML_OP_TURBO_WHT` kernel:** eliminate the CPU graph split so `turbo3`/`turbo4` match `q4_0 + Hadamard` prefill speed on Blackwell/Ada GPUs.
- **256k–1M token SGF scaling:** optimize Tier 2 Orbital disk paging and prefill throughput beyond 100k tokens.
- **Universal D-LSA sidecar mappers:** train and benchmark projection sidecars across `Qwen3.8`, `Qwen4-MoE`, `Gemma4`, and `Granite`.

---

## Quick Start (3 Steps)

### 1. Clone with the custom `llama.cpp` submodule

```bash
git clone --recurse-submodules https://github.com/spixe22/TurboLab.git
cd TurboLab
```

### 2. Build (CUDA example)

```bash
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build llama.cpp/build \
  --target llama-server llama-cli llama-bench llama-lsa-eval llama-sgf-eval test-lsa test-sgf -j
```

### 3. Pick Your Mode & Run

**Mode 1 — Daily Driver (Hadamard Rotation + Q4_0 KV):**
```bash
./llama.cpp/build/bin/llama-server \
  -m models/Qwen3.8-27B-IQ3_S.gguf \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 32768
```

**Mode 2 — Fast 128k Context (D-LSA Sparse Attention):**
```bash
./llama.cpp/build/bin/llama-server \
  -m models/Qwen3.8-27B-IQ3_S.gguf \
  --lsa-projections models/qwen_lsa.gguf --lsa-top-k 2048 \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 131072 --cache-prompt -np 1
```

**Mode 3 — Extreme 256k+ Context in Fixed VRAM (SGF):**
```bash
./llama.cpp/build/bin/llama-server \
  -m models/Qwen3.8-27B-IQ3_S.gguf \
  --sgf --sgf-orbital \
  --sgf-anchor 128 --sgf-wells 384 --sgf-recalled 128 --sgf-bridge 64 --sgf-window 512 \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 262144 -np 1 --no-cache-prompt
```

---

## Deep Dive (Optional Technical Details)

<details>
<summary><b>How to train your own D-LSA sidecar mapper (PyTorch + CUDA)</b></summary>

D-LSA uses lightweight per-layer linear projections (`blk.<il>.lsa_proj_{q,k}.weight`, dimension `d_idx = 64`) to cluster keys with Ward clustering and retrieve only the most relevant `top_k` tokens during FlashAttention (`kv_rows`).

1. Run the self-contained toy end-to-end test (trains 2 layers, exports GGUF, verifies with C++ `test-lsa`):
   ```bash
   python3 trainer/run_toy_example.py
   ```
2. Train a sidecar for your own GGUF model:
   ```bash
   python3 trainer/train_mappers.py \
     --gguf-model models/your-model.gguf \
     --output models/your_lsa.gguf \
     --device cuda --epochs 20
   ```
3. Verify retrieval fidelity vs dense attention at 128k:
   ```bash
   ./llama.cpp/build/bin/llama-lsa-eval -m models/your-model.gguf --text data/unified_train_corpus.txt \
     -ctk q4_0 -ctv q4_0 --n-ctx 128000 --n-nat 64 --copy-src 5000 --copy-len 96 --save-ref ref_128k.bin

   ./llama.cpp/build/bin/llama-lsa-eval -m models/your-model.gguf --text data/unified_train_corpus.txt \
     -ctk q4_0 -ctv q4_0 --sidecar models/your_lsa.gguf --lsa-top-k 2048 \
     --n-ctx 128000 --n-nat 64 --copy-src 5000 --copy-len 96 --ref ref_128k.bin
   ```

See [plans/guide_training_dlsa_mappers.md](plans/guide_training_dlsa_mappers.md) and [docs/LSA_METHODOLOGY_AND_TUNING.md](docs/LSA_METHODOLOGY_AND_TUNING.md).

</details>

<details>
<summary><b>How SGF (Semantic Gravity Fields) works & caveats</b></summary>

SGF keeps physical KV memory constant ($O(1)$) regardless of sequence length:
- **Tier 1 (Gravitational Gist Wells):** merges older tokens into mass-weighted pre-RoPE centroids with `+beta * ln(M)` attention bias.
- **Tier 2 (Orbital Memory + Rehydration):** pages exact historical KV chunks to RAM/disk and dynamically rehydrates the most relevant tokens per turn.

**Important caveats:**
- Always enable `--sgf-orbital` for exact factual recall (Tier 1 alone blurs exact numbers/strings; with Orbital enabled, 31.3k passkey / 2-hop / multi-turn tests pass **3/3**).
- Always run with `-np 1 --no-cache-prompt` in `llama-server` and do not combine SGF with D-LSA in the same session.

</details>

<details>
<summary><b>Hadamard Rotation vs TurboQuant (`turbo3` / `turbo4`)</b></summary>

- Built-in **Hadamard rotation** (`llama_mul_mat_hadamard`, enabled by default for quantized KV caches, disabled via `LLAMA_ATTN_ROT_DISABLE=1`) cuts `q4_0` outlier MSE by **4.2×** (`0.0656 -> 0.0156`) and `q8_0` outlier MSE by **8.0×** with only **0.3% speed overhead** on RTX 5080.
- Experimental `turbo3` / `turbo4` types are included in the `llama.cpp` submodule for quantization research, but currently fall back to CPU for `GGML_OP_TURBO_WHT` on CUDA (causing ~71–79% slower prefill). If testing them, set `LLAMA_ATTN_ROT_DISABLE=1` to avoid double rotation.

</details>

<details>
<summary><b>Adaptive Recurrent Compute & Micro-LoRA</b></summary>

TurboLab also includes layerwise FFN looping, entropy-gated recurrence, and recurrent Micro-LoRA trainers (`trainer/train_*recurrent*.py`), plus coding evaluation suites (`eval_humaneval.py`, `eval_mbpp.py`, `eval_bigcodebench.py`, `eval_cruxeval.py`). See [docs/ARCHITECTURE_AND_CODEGRAPH.md](docs/ARCHITECTURE_AND_CODEGRAPH.md) and [DECISIONS.md](DECISIONS.md).

</details>

---

## Repository Map

| Folder | What's Inside |
| :--- | :--- |
| `llama.cpp/` | Git submodule -> [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`) |
| `trainer/` | D-LSA mapper distillation, recurrent LoRA trainers, and coding eval scripts |
| `benchmarks/` | Long-context SWE/Sphinx benchmark scripts and JSON results |
| `scripts/rtx5080_zen5/` | Ready-made build & launch scripts for RTX 5080 + Ryzen Zen 5 |
| `assets/` | Infographics and demo GIFs used in documentation |
| `docs/` & `plans/` | Correctness audits, tuning guides, hardware optimization notes, and roadmaps |
| `config/` & `data/` | Recurrence configs and calibration/validation corpora |
