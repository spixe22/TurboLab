# TurboLab

**TurboLab** is an experimental research laboratory for long-context LLM inference, KV-cache compression, sparse attention, and adaptive recurrent compute built on top of a custom [`llama.cpp`](https://github.com/spixe22/llama.cpp) submodule (`merge/turboquant-lsa-sgf`).

## Research Areas

1. **D-LSA (Distilled / Dynamic Latent Sparse Attention)**
   - PyTorch distillation trainer for per-layer query/key projection mappers (`trainer/train_mappers.py`, `trainer/run_toy_example.py`).
   - Direct `kv_rows` FlashAttention indexing and Ward clustering in `llama.cpp`, verified with `test-lsa` and `llama-lsa-eval`.
2. **SGF (Semantic Gravity Fields)**
   - Fixed-memory $O(1)$ long-context KV architecture (Tier 1 mass-weighted gist wells + Tier 2 disk-paged Orbital Memory), evaluated via `llama-sgf-eval` and `test-sgf`.
3. **KV-Cache Quantization & Rotation (Hadamard / TurboQuant)**
   - Built-in Hadamard rotation over quantized KV caches (`q4_0`, `q8_0`) alongside experimental `turbo3_0` / `turbo4_0` CUDA & CPU backends.
4. **Adaptive Recurrent Compute & Micro-LoRA**
   - Layerwise recurrence stability auditing (`llama-recurrence-audit`), looped block / recurrent Micro-LoRA trainers (`trainer/train_*recurrent*.py`), and coding benchmarks (`eval_humaneval.py`, `eval_mbpp.py`, `eval_bigcodebench.py`, `eval_cruxeval.py`).

## Repository Layout

- `llama.cpp/` — Git submodule pointing to [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`)
- `trainer/` — D-LSA mapper distillation, recurrent block trainers, and evaluation scripts
- `benchmarks/` — Long-context SWE/Sphinx benchmark scripts and JSON results
- `scripts/rtx5080_zen5/` — Build, deployment, and benchmark scripts for NVIDIA RTX 5080 + Ryzen Zen 5
- `config/` — Recurrence and experiment configurations
- `data/` — Calibration and validation corpora
- `docs/` & `plans/` — Architecture notes, correctness audits, tuning guides, and roadmaps

## Quick Start

```bash
git clone --recurse-submodules https://github.com/spixe22/TurboLab.git
cd TurboLab
```

Build the custom `llama.cpp` submodule (CUDA example):

```bash
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build llama.cpp/build --target llama-server llama-cli llama-bench llama-lsa-eval llama-sgf-eval test-lsa test-sgf -j
```

Run the end-to-end toy D-LSA mapper trainer:

```bash
python3 trainer/run_toy_example.py
```

## Notes

- All experimental features (SGF, D-LSA, TurboQuant, Adaptive Loop Layers) are provided for research and benchmarking.
- See `docs/LSA_CORRECTNESS_AUDIT.md`, `docs/LSA_METHODOLOGY_AND_TUNING.md`, and `DECISIONS.md` for methodology and benchmark logs.
