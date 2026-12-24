# TurboLab

**Run 27B–35B local LLMs at `64k–1,000,000` context on a single 16 GB GPU (RTX 5080) — without OOM or speed collapse.**

> [!NOTE]
> **Experimental Research Lab:** Built around two custom engine submodules — [`basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, Blackwell-native 35B MoE up to **1M tokens**) and [`llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`, dense 27B up to **262k**). Every number below was measured live on one **NVIDIA RTX 5080 (16 GB)**.

![TurboLab Trailer](assets/turbolab-trailer.gif)

---

## Leaderboard (RTX 5080, 16 GB VRAM)

> Execution-verified at `temperature=0.0` (`25 HumanEval` + `25 CRUXEval-O` + live long-context multi-needle recall).

### Top Champions (Best Mode per Workload)

| Rank | Engine & Mode | Verified Context | Context KV VRAM | Host KV RAM | Coding Score | Decode Speed | Verified Recall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Basalt `k8v5` SGF-16k + `--kv-disk`** | **`262k -> 1,000,000`** | `0.28 -> 0.48 GiB` | **`35.2 MiB`** | **`32/50`** *(FP16 parity)* | `701.6 t/s` @ 262k | **1M (`999,488`) 2/2 PASS (`0.69s` Turn-2)** |
| **#2** | **Basalt `k8v4` SGF-16k + `--kv-disk`** | **`262k -> 1,000,000`** | **`0.26 -> 0.46 GiB`** | **`33.0 MiB`** | `30–32/50*` | **`737.3 t/s`** @ 262k | **1M (`999,488`) 2/2 PASS (`0.61s` @ `46.6 t/s`)** |
| **#3** | **Basalt `k8v4` SGF-8k (RAM)** | **`262k`** | **`0.20 GiB`** | `2.14 GiB` | **`32/50`** | **`748 / 400 t/s`** | **156.7k PASS (`146.8 t/s`)** |
| **#4** | **Basalt `int8` SGF-8k + `--kv-disk`** | **`262k`** | `0.22 GiB` | `118 MiB` | **`32/50`** | **`781.1 t/s`** *(+64%)* | **130.6k PASS (`106.4 t/s`)** |
| **#5** | **`llama.cpp` Hadamard + `q4_0` KV** | **`64k–128k`** | `4.50 GiB` @ 262k | `0` | **`43/50`** (`96%` HE) | **`64.0 t/s`** | `4.2×` lower outlier MSE (`0.0156`) |
| **#6** | **`llama.cpp` D-LSA Sparse Attention** | **`128k`** *(1.6% KV)* | `4.55 GiB` @ 262k | `0` | **`43/50`** (`96%` HE) | `+35–78%` @ 128k | **123k-back copy: `88.8%` Top-1 (`KL -84.6%`)** |
| **#7** | **`llama.cpp` SGF Fixed-Memory (`--sgf`)** | **`262k`** | **`13.5 MiB`** *(O(1))* | Paged | **`43/50`** (`96%` HE) | `62.5 t/s` | **31.3k `3/3 (100%)` recall in `167 MiB`** |
| — | *Baseline: Stock FP16 (Basalt / `llama.cpp`)* | *OOM @ 512k / 262k* | *`5.44 / 16.0 GiB`* | *`0`* | *`32/50` / `45/50`* | *`475 / 64.6 t/s`* | *Exceeds 16 GB GPU limit on long context* |

*\*At fixed expert placement (`--expert-cache 6000`), `int8`, `k8v4`, and `k8v5` all achieve **32/32 exact bit-for-bit token parity** between RAM streaming and `O_DIRECT` `--kv-disk`.*

<details>
<summary><b>Full 14-mode Leaderboard (all stock baselines, 512k & 1M NVMe scaling, raw JSON links)</b></summary>

- **Basalt v0.11.0 (`Qwen4-35B-A3B-NVFP4`, 262k–1M):** Full 14-mode tables & memory accounting in [**`docs/BASALT_BASELINE.md`**](docs/BASALT_BASELINE.md) · Raw JSON: [`262k`](benchmarks/basalt_v011_rtx5080_qwen4_35b.json) · [`512k & 1M`](benchmarks/basalt_v011_512k_1m_rtx5080.json)
- **`llama.cpp` (`Qwen3.8-27B-IQ3_S`, 128k–262k):** Full 200-run coding report in [**`docs/REALWORLD_BENCHMARKS.md`**](docs/REALWORLD_BENCHMARKS.md) · Raw JSON: [`realworld_rtx5080_qwen38_27b.json`](benchmarks/realworld_rtx5080_qwen38_27b.json)

| Context (`Qwen4-35B`, NVMe `O_DIRECT`) | Mode | Context KV VRAM | Host RAM | Experts in VRAM | Prefill | Decode (T1 / T2) | Turn-2 Wall | Multi-Needle |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`999,488` (`1M`)** | `k8v4` SGF-16k + Disk (YaRN 4×) | **`0.46 GiB`** *(↓47×)* | **`33.0 MiB`** | **`6,998` (`68%`)** | `1,859 t/s` | `35.7` / **`46.6 t/s`** | **`0.61 s`** | **2/2 PASS (900k & 500k back)** |
| **`999,488` (`1M`)** | `k8v5` SGF-16k + Disk (YaRN 4×) | `0.48 GiB` *(↓46×)* | `35.2 MiB` | `6,987` (`68%`) | **`1,861 t/s`** | `31.3` / `24.2 t/s` | `0.69 s` | **2/2 PASS (900k & 500k back)** |
| **`498,948` (`512k`)** | `k8v4` SGF-16k + Disk (YaRN 2×) | `0.33 GiB` *(↓33×)* | `33.0 MiB` | `7,078` (`69%`) | `3,198 t/s` | **`70.2`** / **`72.9 t/s`** | `0.73 s` | **T1 PASS (450k)** *(T2 quoted needle)* |
| **`498,948` (`512k`)** | `k8v5` SGF-16k + Disk (YaRN 2×) | `0.34 GiB` *(↓32×)* | `35.2 MiB` | `7,067` (`69%`) | **`3,209 t/s`** | `30.9` / `72.8 t/s` | **`0.68 s`** | **T1 PASS (450k)** *(T2 quoted needle)* |

</details>

---

## Pick Your Engine & Mode

```mermaid
flowchart LR
    Start(["16 GB GPU Goal"]) --> E{"Model & Context Target"}
    E -->|"35B MoE @ 262k–1M<br/>(Basalt + NVMe SSD)"| B1["Basalt K8V5 / K8V4 + --kv-disk<br/>0.26-0.48 GiB KV · 33-35 MiB RAM · 700+ t/s @ 262k"]
    E -->|"Dense 27B @ <=64k<br/>(llama.cpp daily coding)"| L1["Hadamard + Q4_0 KV<br/>3.5x less KV · 64.0 t/s · 0 extra files"]
    E -->|"Dense 27B @ 64k–128k<br/>(llama.cpp fast sparse)"| L2["D-LSA Sparse Attention<br/>1.6% KV attended · 88.8% 123k copy"]
    E -->|"Dense 27B @ 256k+<br/>(llama.cpp fixed VRAM)"| L3["SGF Orbital (--sgf-orbital)<br/>13.5 MiB fixed KV · 11.2 GB total VRAM"]
```

---

## How 35B + 1,000,000 Tokens Fits in 16 GB VRAM

![How 35B + 1M Tokens Fit in 16 GB VRAM](assets/vram-anatomy-1m-rtx5080.png)

At **1,048,576 context** on an RTX 5080 (`16,303 MiB`), **86.5% of the GPU holds active 35B model weights** (`6,998` hot MoE experts + base layers) while the **entire 1M context takes only `470 MiB` (`2.9%` of VRAM)** — growing by just **`+0.26 GiB` per additional million tokens**.

---

## Experiment Showcase

### 1. Basalt `O_DIRECT` K8V4 / K8V5 Disk Streaming (`262k -> 1,000,000` Tokens)

![Experiment 4: Basalt 1M Disk Streaming](assets/exp-basalt-1m-disk.gif)

Packs all `k8v4` (`3,264 B`: `INT8 K` + `Hadamard Q4_0 V` + `K scales`) or `k8v5` (`3,712 B`: `Q8_0 K` + `Q5_1 V`) planes inside a single **`4 KiB` `O_DIRECT` NVMe page** (`0 B` scale RAM -> `33–35 MiB` total RAM), moves `idx_pooled` to UVA Host RAM, and locks VRAM to an overflow-proof `16,576`-cell CLOCK pool with 32 pinned SGF anchor blocks. Every GiB freed from KV becomes `~600` extra hot MoE experts in VRAM (`+64.4%` decode speed).

<details>
<summary><b>Charts & details: 262k baseline comparison + 512k/1M NVMe scaling curve</b></summary>

![Basalt 1M Context Scaling on RTX 5080](assets/basalt-1m-context-rtx5080.png)
![Basalt v0.11.0 262k Modes on RTX 5080](assets/basalt-v011-baseline-rtx5080.png)

Full 14-mode report & recipes: [**`docs/BASALT_BASELINE.md`**](docs/BASALT_BASELINE.md).

</details>

---

### 2. Hadamard KV Rotation + `Q4_0` vs TurboQuant (`llama.cpp`)

![Experiment 1: Hadamard KV Rotation](assets/exp-kv-hadamard.gif)

Rotating K/V channels with a Fast Walsh-Hadamard Transform before 4-bit quantization flattens `20×+` outlier spikes — cutting `q4_0` outlier MSE **4.2×** (`0.0656 -> 0.0156`) and `q8_0` MSE **8.0×** at **0.3% speed overhead** (`64.0 tok/s`, **96% HumanEval**).

<details>
<summary><b>Metrics & research links (QuaRot / TurboQuant / llama.cpp#21038)</b></summary>

- **QuaRot:** Ashkboos et al., ETH Zurich / IST Austria — [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456)
- **TurboQuant / PolarQuant:** Google Research — upstream Hadamard rotation in [`ggml-org/llama.cpp#21038`](https://github.com/ggml-org/llama.cpp/pull/21038)

| KV Format (`Qwen3.8-27B`, RTX 5080) | Bits/Val | Outlier MSE | Cosine | Prefill (`pp2048`) | Decode (`tg128`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `f16 / f16` (Baseline) | 16.00 | `0.0000` | `1.0000` | `2,632 t/s` | `64.6 t/s` |
| `q8_0 / q8_0` + Hadamard | 8.50 | **`0.00006` (↓8.0×)** | **`0.99999`** | `2,603 t/s` (-1.1%) | `64.1 t/s` (-0.7%) |
| **`q4_0 / q4_0` + Hadamard (Best)** | **4.50** | **`0.0156` (↓4.2×)** | **`0.9977`** | **`2,589 t/s` (-1.6%)** | **`64.0 t/s` (-0.9%)** |
| `q4_0 / q4_0` (No rotation) | 4.50 | `0.0656` | `0.9893` | `2,597 t/s` | `64.2 t/s` |
| `turbo3` / `turbo4` *(CPU WHT fallback)* | 3.50 / 4.25 | — | — | `760 / 558 t/s` | `53.3 / 48.6 t/s` |

</details>

---

### 3. D-LSA Sparse Attention at 128,000 Tokens (`llama.cpp`, 62.5× Sparsity)

![Experiment 2: D-LSA 128k Sparse Attention](assets/exp-dlsa-128k.gif)

Projects queries into a 64D latent space, scores Ward-clustered KV buckets, and attends to **only `2,048` of `128,000` tokens (1.6%)** — retrieving exact passages **123,000 tokens back** (`88.8%` Top-1, **`KL -84.6%`** vs StreamingLLM, `PPL 1.22`).

<details>
<summary><b>128k evaluation table, research paper & D-LSA sidecar training</b></summary>

- **Latent Sparse Attention (D-LSA):** Kubicek, Caciolai, Whittington, Hoefler et al. — [`arXiv:2610.42147`](https://arxiv.org/abs/2610.42147)

| Mode (`Qwen3.8-27B`, `ctx=128,000`, `q4_0` KV) | KV Attended | `nat` KL vs Dense | `nat` Top-1 | **`copy` PPL (123k back)** | **`copy` KL** | **`copy` Top-1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Reference | 100% | `0.000` | `100.0%` | `1.37` | `0.000` | `100.0%` |
| StreamingLLM (`NO_QUERY`) | 1.6% | `0.345` | `84.4%` | `7.47` (collapsed) | `3.929` | `61.3%` |
| **Query-Aware D-LSA (`qwen_lsa.gguf`)** | **1.6%** | **`0.184` (-46.7%)** | **`89.1%`** | **`1.22`** | **`0.605` (-84.6%)** | **`88.8%` (+27.5 pp)** |

Train your own sidecar mapper: `python3 trainer/train_mappers.py --gguf-model models/your.gguf --output models/your_lsa.gguf --device cuda --epochs 20` (see [docs/LSA_METHODOLOGY_AND_TUNING.md](docs/LSA_METHODOLOGY_AND_TUNING.md)).

</details>

---

### 4. SGF Fixed-Memory Long Context (`llama.cpp`, 40.8× Compression)

![Experiment 3: SGF Fixed-Memory Orbital Recall](assets/exp-sgf-orbital.gif)

Locks physical KV memory to a constant $O(1)$ budget (`13.5–167 MiB`) by compressing old tokens into Tier 1 gravitational gist wells and paging exact history to Tier 2 Orbital Memory for on-demand rehydration — achieving **3/3 (100%) recall** at `31.3k` (`0/3` for sliding window) and **262k context in `11.2 / 16.0 GB` VRAM** at `62.5 tok/s`.

<details>
<summary><b>SGF paper, recall breakdown & 200-run HumanEval/CRUXEval-O chart</b></summary>

- **Semantic Gravity Fields (SGF):** [`arXiv:2612.17084`](https://arxiv.org/abs/2612.17084)

![Real-World Task Quality on RTX 5080](assets/realworld-eval-rtx5080.png)

**Caveats:** Always enable `--sgf-orbital` for exact factual recall, run with `-np 1 --no-cache-prompt`, and do not combine SGF with D-LSA in the same session. Full report: [**`docs/REALWORLD_BENCHMARKS.md`**](docs/REALWORLD_BENCHMARKS.md).

</details>

---

## Quick Start (Both Engines)

**Prerequisites:** `git`, `cmake` (3.24+), C++17/20 compiler, NVIDIA CUDA Toolkit (`nvcc`), and Python 3.10+ (for `trainer/`, `benchmarks/`, and `basalt serve`).

```bash
git clone --recurse-submodules https://github.com/spixe22/TurboLab.git
cd TurboLab
```

### Engine A — Basalt (`Qwen4-35B-A3B-NVFP4`, `262k -> 1,000,000` Tokens)

```bash
cmake -S basalt -B basalt/build -DCMAKE_BUILD_TYPE=Release
cmake --build basalt/build -j$(nproc)

# 262k Multi-Turn (FP16 accuracy parity, 285 MiB KV VRAM, 35 MiB host RAM)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./basalt/bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile basalt/data/profiles/qwen4exp-40x256.prof --mmap-experts \
  --kv k8v5 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 262144 --kv-pool 262144

# 1,000,000-Token Context on 16 GB VRAM (0.46 GiB KV VRAM, 33 MiB host RAM, 6,998 VRAM experts)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./basalt/bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile basalt/data/profiles/qwen4exp-40x256.prof --mmap-experts \
  --kv k8v4 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 1048576 --kv-pool 1048576 \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144
```

### Engine B — `llama.cpp` (Dense GGUF Models, `32k -> 262k`)

```bash
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build llama.cpp/build \
  --target llama-server llama-cli llama-bench llama-lsa-eval llama-sgf-eval test-lsa test-sgf -j$(nproc)

# Verify C++ engines (zero model download needed)
./llama.cpp/build/bin/test-lsa && ./llama.cpp/build/bin/test-sgf

# Mode 1: Daily Driver (Hadamard + Q4_0 KV)
./llama.cpp/build/bin/llama-server -m models/model.gguf -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 32768

# Mode 2: 128k D-LSA Sparse Attention
./llama.cpp/build/bin/llama-server -m models/model.gguf --lsa-projections models/qwen_lsa.gguf --lsa-top-k 2048 \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 131072 --cache-prompt -np 1

# Mode 3: 262k SGF Fixed-Memory KV
./llama.cpp/build/bin/llama-server -m models/model.gguf --sgf --sgf-orbital \
  --sgf-anchor 128 --sgf-wells 384 --sgf-recalled 128 --sgf-bridge 64 --sgf-window 512 \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 262144 -np 1 --no-cache-prompt
```

*(Optional — for `trainer/` or `benchmarks/`: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

---

## Roadmap & Repository Map

- **Completed:** 1,000,000-token 2-turn context on 16 GB RTX 5080 (`basalt` K8V4/K8V5 `O_DIRECT` `--kv-disk`), 128k D-LSA sidecars, and 200-run coding benchmarks on both engines.
- **Next:** CUDA `GGML_OP_TURBO_WHT` kernel for `turbo3`/`turbo4` in `llama.cpp`, faster `1M+` QSA prefill indexing in `basalt`, and universal D-LSA mappers across `Qwen4-MoE` / `Gemma4`.

| Folder | What's Inside |
| :--- | :--- |
| `basalt/` | Git submodule -> [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, v0.11.0 + SGF-16k + `k8v4`/`k8v5` `O_DIRECT` disk) |
| `llama.cpp/` | Git submodule -> [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`, Hadamard + D-LSA + SGF) |
| `benchmarks/` | Evaluation runners (`run_basalt_eval.py`, `run_realworld_eval.py`) & verified RTX 5080 JSON reports |
| `trainer/` | D-LSA mapper distillation, recurrent Micro-LoRA trainers, and coding eval harnesses |
| `assets/` | Clean Editorial Light trailer, experiment GIFs, and HiDPI benchmark infographics |
| `docs/` & `plans/` | Full Basalt & `llama.cpp` reports, correctness audits, and tuning guides |
| `scripts/` & `config/` | Ready-made RTX 5080 + Ryzen Zen 5 build/launch scripts and experiment configs |
