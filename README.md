# TurboLab

> [!NOTE]
> **Experimental Research Lab:** TurboLab is an open, hands-on research playground for testing extreme long-context LLM inference techniques on consumer GPUs (16 GB VRAM). Features range from **production-ready** (Hadamard + `q4_0` KV) to **verified research** (D-LSA at 128k) and **early experimental** (SGF fixed-memory KV).

**Run big local LLMs (27B–35B+) at massive context lengths (64k–1,000,000 tokens) on a single consumer GPU (16 GB VRAM) — without running out of memory or losing speed.**

![TurboLab Trailer](assets/turbolab-trailer.gif)

---

## Why TurboLab Exists

When you load a 27B model onto a 16 GB GPU (like an RTX 5080 or RTX 4080), the weights alone take ~11 GB. The moment you feed a long document, codebase, or multi-hour chat, the **KV cache** explodes in memory (`19.0 GB` in FP16 at 128k -> OOM) and dense decode slows from `64.0` to `35.2 tok/s`.

**TurboLab** is an experimental research lab built around two custom engine submodules — [`llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`) and [`basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`). It brings together independent long-context breakthroughs — **Hadamard KV Rotation**, **D-LSA Sparse Attention**, **Semantic Gravity Fields (SGF)**, and **Self-Contained `O_DIRECT` K8V4/K8V5 Disk Streaming** — with reproducible benchmarks and training tools.

---

## TurboLab Leaderboard (NVIDIA RTX 5080, 16 GB VRAM)

> All rows below are execution-verified on the same **NVIDIA GeForce RTX 5080 (16 GB)** (`temperature=0.0`, 25 HumanEval + 25 CRUXEval-O tasks + live long-context needle recall).

### Track A — Basalt v0.11.0 (`Qwen4-35B-A3B-NVFP4`, `262,144` Context, `--mmap-experts`, DFlash2 ON)

| Rank | Configuration | Context KV VRAM | Host KV RAM | Experts in VRAM | Coding Score (HE + CX) | Decode (HE / CX) | Long-Context Recall | Best For |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **TurboLab `k8v5` SGF-16k + `--kv-disk`** | `0.28 GiB` | **`35.2 MiB`** | `7,108` (`69%`) | **`32/50` (`88%` / `40%`)** | `701.6` / `338.7 t/s` | **156.7k 2-turn PASS (`0.19s` T2)** | Best overall multi-turn 262k–1M (FP16 parity, tiny RAM) |
| **#2** | **TurboLab `k8v4` SGF-8k (RAM)** | **`0.20 GiB`** | `2.14 GiB` | **`7,155` (`70%`)** | **`32/50` (`84%` / `44%`)** | `748.1` / **`400.0 t/s`** | **156.7k PASS (`146.8 t/s`)** | Min KV VRAM + fastest ultra-long decode & CRUXEval-O |
| **#3** | **TurboLab `int8` SGF-8k + `--kv-disk`** | `0.22 GiB` | `118 MiB` | `7,146` (`70%`) | **`32/50` (`84%` / `44%`)** | **`781.1`** / `351.6 t/s` | **130.6k PASS (`106.4 t/s`)** | Peak single-turn HumanEval throughput (`+64.4%`) |
| **#4** | **TurboLab `k8v4` SGF-16k + `--kv-disk`** | `0.26 GiB` | **`33.0 MiB`** | `7,118` (`70%`) | `30/50*` (`76%` / `44%`) | `737.3` / `386.5 t/s` | **156.7k 2-turn PASS (`0.22s` T2)** | Absolute lowest total RAM + VRAM disk footprint |
| **#5** | **TurboLab `k8v5` SGF-8k (RAM)** | `0.21 GiB` | `2.43 GiB` | `7,149` (`70%`) | **`32/50` (`88%` / `40%`)** | `721.3` / `343.6 t/s` | **156.7k PASS (`123.2 t/s`)** | Exact FP16 coding parity with lowest RAM-mode VRAM |
| 6 | Stock `int8 --kv-resident 20480 --kv-disk` | `0.65 GiB` | `118 MiB` | `6,880` (`67%`) | `32/50` (`88%` / `40%`) | `763.3` / `373.4 t/s` | Baseline disk | Stock upstream best |
| 7 | Stock `int8` (All VRAM) | `3.17 GiB` | `0` | `5,444` (`53%`) | `32/50` (`80%` / `48%`) | `650.0` / `313.4 t/s` | All in VRAM | No streaming |
| 8 | Stock `fp16` (Baseline) | `5.44 GiB` | `0` | `3,975` (`39%`) | `32/50` (`88%` / `40%`) | `475.1` / `224.4 t/s` | All in VRAM | Reference precision |
| 9 | Stock `nvfp4 --kv-resident 20480` | `0.56 GiB` | `~1.5 GiB` | `6,937` (`68%`) | `28/50` (`76%` / `36%`) | `768.6` / `391.3 t/s` | — | Fast, `-12pp` HumanEval drop |
| 10 | Stock `nvfp4` (Hadamard K) | `1.85 GiB` | `0` | `6,155` (`60%`) | `27/50` (`72%` / `36%`) | `717.0` / `324.9 t/s` | — | `-16pp` HumanEval drop |

*\*At fixed expert placement (`--expert-cache 6000`), `int8`, `k8v4`, and `k8v5` all achieve **32/32 exact bit-for-bit token parity** between RAM streaming and `O_DIRECT` `--kv-disk`.*

### Track B — `llama.cpp` (`Qwen3.8-27B-IQ3_S`, `128k–262k` Context)

| Rank | Configuration | Context KV VRAM @ 262k | Total VRAM @ 262k | Coding Score (HE + CX) | Decode Speed | Long-Context Verification | Best For |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Hadamard + `q4_0` KV** *(Recommended)* | `4.50 GiB` | `15.7 / 16.0 GB` | **`43/50` (`96%` / `76%`)** | **`64.0 tok/s`** | `4.2×` lower outlier MSE (`0.0156`) | Daily coding & chat up to 64k–128k |
| **#2** | **D-LSA Sparse Attention (`q4_0` + `qwen_lsa.gguf`)** | `4.50 GiB` | `15.7 / 16.0 GB` | **`43/50` (`96%` / `76%`)** | `64.0 tok/s` (dense-free) | **128k (1.6% KV): `88.8%` far-copy Top-1** | Fast 64k–128k codebases & docs |
| **#3** | **SGF Fixed-Memory (`--sgf --sgf-orbital`)** | **`13.5 MiB`** *(locked)* | **`11.2 / 16.0 GB`** | **`43/50` (`96%` / `76%`)** | `62.5 tok/s` | **31.3k `3/3 (100%)` recall in 167 MiB** | Strict 16 GB VRAM cap at 262k–4M |
| 4 | Baseline `f16` KV (No Compression) | `16.00 GiB` (**OOM**) | `27.2 GB` (**OOM**) | `45/50` (`96%` / `84%` @ 16k) | `64.6 tok/s` (@ 2k) | OOM above ~32k on 16 GB GPU | Short-context reference only |

### Track C — Extreme Long-Context Scaling (`512k` & `1,000,000` Tokens on a Single 16 GB RTX 5080, NVMe `O_DIRECT`)

| Context Length | Mode (`Qwen4-35B-A3B-NVFP4`, YaRN) | Context KV VRAM (vs FP16) | Host Disk RAM | Experts in VRAM | Prefill Speed | Decode (Turn 1 / Turn 2) | Turn-2 Wall Time | Multi-Needle Recall (10% & 50% depth) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`999,488` (`1M`)** | **TurboLab `k8v4` SGF-16k + `--kv-disk`** | **`0.46 GiB`** *(47× vs 21.8 GiB OOM)* | **`33.0 MiB`** | **`6,998` (`68%`)** | `1,859 tok/s` | `35.7` / **`46.6 tok/s`** | **`0.61 s`** | **2/2 PASS (`829417` @ 900k back, `517382` @ 500k back)** |
| **`999,488` (`1M`)** | **TurboLab `k8v5` SGF-16k + `--kv-disk`** | **`0.48 GiB`** *(46× vs 21.8 GiB OOM)* | **`35.2 MiB`** | `6,987` (`68%`) | **`1,861 tok/s`** | `31.3` / `24.2 tok/s` | `0.69 s` | **2/2 PASS (`829417` @ 900k back, `517382` @ 500k back)** |
| **`498,948` (`512k`)** | **TurboLab `k8v4` SGF-16k + `--kv-disk`** | **`0.33 GiB`** *(33× vs 10.9 GiB OOM)* | **`33.0 MiB`** | **`7,078` (`69%`)** | `3,198 tok/s` | **`70.2`** / **`72.9 tok/s`** | `0.73 s` | **Turn-1 PASS (`741852` @ 450k back)** *(T2 quoted needle)* |
| **`498,948` (`512k`)** | **TurboLab `k8v5` SGF-16k + `--kv-disk`** | **`0.34 GiB`** *(32× vs 10.9 GiB OOM)* | **`35.2 MiB`** | `7,067` (`69%`) | **`3,209 tok/s`** | `30.9` / `72.8 tok/s` | **`0.68 s`** | **Turn-1 PASS (`741852` @ 450k back)** *(T2 quoted needle)* |

> Raw 512k & 1M NVMe telemetry JSON: [`benchmarks/basalt_v011_512k_1m_rtx5080.json`](benchmarks/basalt_v011_512k_1m_rtx5080.json)

---

## Experiment Showcase

### Experiment 1 — Hadamard KV Rotation + Q4_0 vs TurboQuant

> **Original Research:**
> - **QuaRot:** *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (Ashkboos et al., ETH Zurich / IST Austria) — [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456)
> - **TurboQuant / PolarQuant / QJL:** Google Research (ICLR 2026 / AISTATS 2026) — upstream Hadamard KV rotation integrated in [`ggml-org/llama.cpp#21038`](https://github.com/ggml-org/llama.cpp/pull/21038)

![Experiment 1: Hadamard KV Rotation](assets/exp-kv-hadamard.gif)

**Why it matters:** Raw KV channels have sharp outlier spikes (20×+ above average) that ruin naive 4-bit quantization. Rotating K/V with a Fast Walsh-Hadamard Transform before quantizing spreads spikes evenly across all dimensions — cutting `q4_0` outlier MSE **4.2×** and `q8_0` MSE **8.0×** at **0.3% speed cost**.

| KV Format (`Qwen3.8-27B`, RTX 5080) | Bits/Val | Outlier MSE | Cosine | Prefill (`pp2048`) | Decode (`tg128`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `f16 / f16` (Baseline) | 16.00 | `0.0000` | `1.0000` | `2,632 t/s` | `64.6 t/s` |
| `q8_0 / q8_0` + Hadamard | 8.50 | **`0.00006` (↓8.0×)** | **`0.99999`** | `2,603 t/s` (-1.1%) | `64.1 t/s` (-0.7%) |
| **`q4_0 / q4_0` + Hadamard (Best)** | **4.50** | **`0.0156` (↓4.2×)** | **`0.9977`** | **`2,589 t/s` (-1.6%)** | **`64.0 t/s` (-0.9%)** |
| `q4_0 / q4_0` (No rotation) | 4.50 | `0.0656` | `0.9893` | `2,597 t/s` | `64.2 t/s` |
| `turbo3 / turbo3` (CPU WHT fallback) | 3.50 | — | — | `760 t/s` (-70.6%) | `53.3 t/s` (-16.8%) |
| `turbo4 / turbo4` (CPU WHT fallback) | 4.25 | — | — | `558 t/s` (-78.5%) | `48.6 t/s` (-24.1%) |

---

### Experiment 2 — D-LSA Sparse Attention at 128,000 Tokens (62.5× Sparsity)

> **Original Research:**
> - **Latent Sparse Attention (D-LSA):** *Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention* (Kubicek, Caciolai, Whittington, Hoefler et al., Prefrontal AI & ETH Zurich) — [`arXiv:2610.42147`](https://arxiv.org/abs/2610.42147)

![Experiment 2: D-LSA 128k Sparse Attention](assets/exp-dlsa-128k.gif)

**Why it matters:** At 128k tokens, dense attention reads the entire KV cache on every generated token (`64.0 -> 35.2 t/s`). D-LSA projects each query into a 64D latent space, scores Ward-clustered KV buckets in microseconds, and attends to **only `2,048` of `128,000` tokens (1.6%)** — while still retrieving exact passages **123,000 tokens back**.

| Mode (`Qwen3.8-27B`, `ctx=128,000`, `q4_0` KV) | KV Attended | `nat` KL vs Dense | `nat` Top-1 | **`copy` PPL (123k back)** | **`copy` KL** | **`copy` Top-1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Reference | 100% | `0.000` | `100.0%` | `1.37` | `0.000` | `100.0%` |
| StreamingLLM (`NO_QUERY`) | 1.6% | `0.345` | `84.4%` | `7.47` (collapsed) | `3.929` | `61.3%` |
| **Query-Aware D-LSA (`qwen_lsa.gguf`)** | **1.6%** | **`0.184` (-46.7%)** | **`89.1%`** | **`1.22`** | **`0.605` (-84.6%)** | **`88.8%` (+27.5 pp)** |

---

### Experiment 3 — SGF Fixed-Memory Long Context (40.8× Compression in 167 MiB)

> **Original Research:**
> - **Semantic Gravity Fields (SGF):** Two-tier fixed-memory long-context KV architecture (Tier 1 gravitational gist wells + Tier 2 Orbital Memory & rehydration) — [`arXiv:2612.17084`](https://arxiv.org/abs/2612.17084)

![Experiment 3: SGF Fixed-Memory Orbital Recall](assets/exp-sgf-orbital.gif)

**Why it matters:** When you need 256k+ context on a strict 16 GB GPU, even 4-bit KV eventually overflows. **Semantic Gravity Fields (SGF)** locks physical KV memory to a fixed cell budget (`768` cells = **`167.4 MiB`**) by merging old tokens into Tier 1 gravitational gist wells and paging exact history to Tier 2 Orbital Memory for on-demand rehydration.

| Mode (`Qwen3.8-27B`, `q4_0` KV, 768 cells = `167.4 MiB`) | Tokens | Compression | Recall (`passkey` / `2-hop` / `multiturn`) | Prefill |
| :--- | :---: | :---: | :---: | :---: |
| Equal-Memory Sliding Window | 31,308 | 40.77× | `0.0%` (0/3) | `2,835 t/s` |
| SGF Tier 1 Only (Gist Wells) | 31,308 | 40.77× | `0.0%` (0/3) | `933 t/s` |
| **SGF Full (Tier 1 + Tier 2 Orbital)** | **31,308** | **40.77×** | **`100.0%` (3/3)** | `764 t/s` |

> Live 256k-context `llama-server` smoke test on RTX 5080 (`-c 262144 --sgf --sgf-orbital`): **`11.5 / 16.0 GB` VRAM**, **`62.5 tok/s`** decode.

---

## Real-World Task Benchmarks (HumanEval + CRUXEval-O)

![Real-World Task Quality on RTX 5080](assets/realworld-eval-rtx5080.png)

> **200 execution-verified coding runs** on RTX 5080 (`Qwen3.8-27B`, post-merge `033c01468`): **96.0% HumanEval Pass@1 (24/25)** across all 4 modes, and **0 extra CRUXEval regressions** from D-LSA or SGF over `Q4_0`.
> Full methodology, per-mode tables & reproduction script: [**`docs/REALWORLD_BENCHMARKS.md`**](docs/REALWORLD_BENCHMARKS.md) · Raw JSON: [`benchmarks/realworld_rtx5080_qwen38_27b.json`](benchmarks/realworld_rtx5080_qwen38_27b.json)

---

## Experiment 4 — Basalt v0.11.0 Engine Port (`Qwen4-35B-A3B-NVFP4` @ `262k -> 1,000,000` Tokens)

![Basalt 1M Context on RTX 5080](assets/basalt-1m-context-rtx5080.png)

![Basalt v0.11.0 + TurboLab Upgrades on RTX 5080](assets/basalt-v011-baseline-rtx5080.png)

> Ported TurboLab's **SGF-Compact resident pool + CLOCK Anchor Pinning + UVA Host Indexer** and added **hybrid `k8v4` / `k8v5` RAM & self-contained `O_DIRECT` `--kv-disk` streaming** on [`spixe22/basalt`](https://github.com/spixe22/basalt) (`basalt/` submodule): **47× smaller Context KV at 1M (`21.78 GiB OOM -> 0.46 GiB`)**, **`33–35 MiB` total host disk RAM** (0 B per-layer scale tables, 32/32 bit-exact vs RAM), **`6,998` hot MoE experts still in VRAM at 1M (`68%`)**, and **verified 2-turn `999,488`-token (`1M`) NVMe disk recall (`0.61s` Turn-2, `46.6 tok/s`, both 900k-back and 500k-back passkeys retrieved)**.
> Full report, recipes & 14-mode tables: [**`docs/BASALT_BASELINE.md`**](docs/BASALT_BASELINE.md) · Raw JSON: [`262k`](benchmarks/basalt_v011_rtx5080_qwen4_35b.json) · [`512k & 1M`](benchmarks/basalt_v011_512k_1m_rtx5080.json)

---

## Which Mode Should I Use?

```mermaid
flowchart LR
    Start(["Your Goal on a 16 GB GPU"]) --> Q1{"How long is your context?"}
    Q1 -->|"Up to ~32k–64k<br/>(Daily coding / chat)"| M1["Mode 1: Hadamard + Q4_0 KV<br/>99% speed · 3.5x less KV · 0 extra files"]
    Q1 -->|"64k–128k+<br/>(Whole repos, fast decode)"| M2["Mode 2: D-LSA Sparse Attention<br/>62.5x sparse · 88.8% 123k copy"]
    Q1 -->|"256k–4M<br/>(Massive logs / strict VRAM cap)"| M3["Mode 3: SGF Fixed-Memory KV<br/>167 MiB fixed KV · 40x+ compression"]
```

| Mode | Best For | Memory Saved | Speed & Quality Impact | Extra Files Needed |
| :--- | :--- | :---: | :---: | :---: |
| **1. Hadamard + `q4_0` KV** *(Recommended default)* | Everyday coding, chat, RAG up to 64k | **3.5× smaller KV** | **−0.9% decode**, **4.2× lower outlier MSE** | None |
| **2. D-LSA Sparse Attention** | 64k–128k codebases & long docs | **62.5× sparser attention** (1.6% KV at 128k) | **88.8% far-copy Top-1** (`PPL 1.22`), **+35% to +78% faster decode** | Tiny `.gguf` sidecar (`~1–30 MB`) |
| **3. SGF Fixed-Memory (`--sgf`)** *(Experimental)* | 256k–4M context on strict 16 GB VRAM | **Fixed ~167 MiB KV** (40×+ compression) | Prefill ~3.5× slower; decode stays fast (`~62.5 t/s`) | None |

---

## Full Benchmark Dashboard (NVIDIA RTX 5080, 16 GB)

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

## Quick Start (Verified Clean-Room Setup)

**Prerequisites:** `git`, `cmake` (3.24+), C++17 compiler, NVIDIA CUDA Toolkit (`nvcc`) for GPU builds (or Xcode/Metal on macOS), and Python 3.10+ (only needed for `trainer/` and `benchmarks/`).

### 1. Clone with the custom `llama.cpp` submodule

```bash
git clone --recurse-submodules https://github.com/spixe22/TurboLab.git
cd TurboLab
```

*(If you already cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.)*

### 2. Build (CUDA example, ~4–5 min clean build)

```bash
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build llama.cpp/build \
  --target llama-server llama-cli llama-bench llama-lsa-eval llama-sgf-eval test-lsa test-sgf -j$(nproc)
```

Verify the C++ engines right away (zero model downloads required):
```bash
./llama.cpp/build/bin/test-lsa
./llama.cpp/build/bin/test-sgf
```

*(Optional — only for D-LSA mapper training or real-world benchmarks:)*
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pick Your Mode & Run

Place your `.gguf` model in `models/` (e.g. `mkdir -p models`), then launch `llama-server`:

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

- Built-in **Hadamard rotation** (`llama_mul_mat_hadamard`, enabled by default in upstream `llama.cpp` for quantized KV caches, disabled via `LLAMA_ATTN_ROT_DISABLE=1`) cuts `q4_0` outlier MSE by **4.2×** (`0.0656 -> 0.0156`) and `q8_0` outlier MSE by **8.0×** with only **0.3% speed overhead** on RTX 5080.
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
| `benchmarks/` | Post-merge real-world evaluation runner (`run_realworld_eval.py`) and JSON reports |
| `scripts/rtx5080_zen5/` | Ready-made build & launch scripts for RTX 5080 + Ryzen Zen 5 |
| `assets/` | Infographics and demo GIFs used in documentation |
| `docs/` & `plans/` | Correctness audits, tuning guides, hardware optimization notes, and roadmaps |
| `config/` & `data/` | Recurrence configs and calibration/validation corpora |
