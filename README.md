# TurboLab

**Run 27B–35B local LLMs at `256k` (`262,144`) context on a single 16 GB GPU (RTX 5080) — up to `46/50` coding (`KLD 0.03529`) on Muse 30B `STQ-3.50bpw`, with verified headroom up to `512k` and `1M` tokens.**

> [!NOTE]
> **Experimental Research Lab:** Built around two custom engine submodules — [`basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, Blackwell-native Qwen4-35B MoE & Muse Glimmer 1.5 30B STQ) and [`llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`, dense 27B). Our primary engineering target is fast, lossless **`256k` (`262,144`)** daily inference on 16 GB VRAM; **`512k` and `1M`** are included as capability-ceiling proofs.

![TurboLab Trailer](assets/turbolab-trailer.gif)

---

## Leaderboard — Primary `256k` (`262,144`) Target (RTX 5080, 16 GB VRAM)

> Execution-verified at `temperature=0.0` (`25 HumanEval` + `25 CRUXEval-O` + live long-context needle recall).

| Rank | Engine & Mode (`256k` Target) | Context KV VRAM @ 256k | Host KV RAM | Hot VRAM Experts | Coding Score | Decode Speed | Verified Recall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Basalt Muse `STQ-3.50bpw` `int8` + SGF-512 CLOCK** | **`14.9 GiB`** *(total)* | `0.70 GiB` embd + Host | — *(30B dense)* | **`46/50` (`92%`)** | `367.5` / `164.7 t/s` | **156.8k 2/2 PASS (`0.77s` T2, KLD `0.03529`)** |
| **#2** | **Basalt Muse `STQ-3.00bpw` `int8` + SGF-512 CLOCK** | **`14.2 GiB`** *(total)* | Host | — *(30B dense)* | **`45/50` (`90%`)** | `380.3` / **`172.6 t/s`** | **156.8k 2/2 PASS (`0.75s` T2)** |
| **#3** | **Basalt Muse `STQ-2.50bpw` `k8v4` + SGF-512 CLOCK** | **`13.0 GiB`** *(total)* | Host | — *(30B dense)* | **`45/50` (`90%`)** | **`398.4`** / `149.0 t/s` | **156.8k 2/2 PASS (`89.5%` hit, `124.2` T2)** |
| **#4** | **Basalt Muse `STQ-3.50bpw` `k8v4` + `O_DIRECT` Disk** | **`14.9 GiB`** *(total)* | **`14 MiB`** KV (`+0.70 GiB` embd) | — *(30B dense)* | **`46/50` (`92%`)** | `293.2` / `104.8 t/s` | **156.8k 2/2 PASS (`81.1%` hit)** |
| **#5** | **Basalt Muse `STQ-2.50bpw` `k8v4` + `O_DIRECT` Disk** | **`12.6 GiB`** *(total)* | **`14 MiB`** | — *(30B dense)* | **`45/50` (`90%`)** | `316.6` / `110.6 t/s` | **156.8k 2/2 + 512k (`499k`) PASS (`117.9 t/s`)** |
| **#6** | **Basalt Qwen4 `k8v5` SGF-16k + `--kv-disk`** | `0.28 GiB` | **`35.2 MiB`** | `7,108` (`69%`) | **`32/50`** *(FP16 parity)* | `701.6` / `338.7 t/s` | **156.7k 2-turn PASS (`0.19s` T2)** |
| **#7** | **Basalt Qwen4 `k8v4` SGF-8k (RAM)** | **`0.20 GiB`** | `2.14 GiB` | **`7,155` (`70%`)** | **`32/50`** | `748.1` / **`400.0 t/s`** | **156.7k PASS (`146.8 t/s`)** |
| **#8** | **Basalt Qwen4 `int8` SGF-8k + `--kv-disk`** | `0.22 GiB` | `118 MiB` | `7,146` (`70%`) | **`32/50`** | **`781.1`** / `351.6 t/s` | **130.6k PASS (`106.4 t/s`)** |
| **#9** | **Basalt Qwen4 `k8v4` SGF-16k + `--kv-disk`** | `0.26 GiB` | **`33.0 MiB`** | `7,118` (`70%`) | `30–32/50*` | `737.3` / `386.5 t/s` | **156.7k 2-turn PASS (`0.22s` T2)** |
| **#10** | **`llama.cpp` Hadamard + `q4_0` KV** | `4.50 GiB` | `0` | — *(27B dense)* | **`43/50`** (`96%` HE) | **`64.0 t/s`** | `4.2×` lower outlier MSE (`0.0156`) |
| **#11** | **`llama.cpp` D-LSA Sparse Attention** | `4.55 GiB` | `0` | — *(27B dense)* | **`43/50`** (`96%` HE) | `+35–78%` @ 128k | **128k (1.6% KV): `88.8%` far-copy Top-1** |
| **#12** | **`llama.cpp` SGF Fixed-Memory (`--sgf`)** | **`13.5 MiB`** *(O(1))* | Paged | — *(27B dense)* | **`43/50`** (`96%` HE) | `62.5 t/s` | **31.3k `3/3 (100%)` recall in `167 MiB`** |
| — | *Baseline: Stock FP16 (Basalt Qwen4 / `llama.cpp`)* | *`5.44 / 16.0 GiB`* | *`0`* | *`3,975` (`39%`) / OOM* | *`32/50` / `45/50`* | *`475.1` / OOM* | *FP16 OOMs at 256k on `llama.cpp`* |

*\*At fixed expert placement (`--expert-cache 6000`), `int8`, `k8v4`, and `k8v5` all achieve **32/32 exact bit-for-bit token parity** between RAM streaming and `O_DIRECT` `--kv-disk`. Full tables: [**`docs/BASALT_BASELINE.md`**](docs/BASALT_BASELINE.md) · [**`docs/MUSE_BASELINE.md`**](docs/MUSE_BASELINE.md) · [**`docs/REALWORLD_BENCHMARKS.md`**](docs/REALWORLD_BENCHMARKS.md).*

### Capability Ceiling — Beyond `256k` (`512k` & `1,000,000` Tokens on NVMe `O_DIRECT`)

To show the true headroom of the `256k` architecture without touching a single line of code, we pushed the same `16 GB RTX 5080` (`Qwen4-35B-A3B-NVFP4` + YaRN) to **`512k`** and **`1,000,000` tokens**:

| Context Ceiling | Mode (`BASALT_SGF_COMPACT=1 HOST_INDEXER=1`) | Context KV VRAM (vs FP16 OOM) | Host Disk RAM | Hot VRAM Experts | Prefill | Decode (T1 / T2) | Turn-2 Wall | Multi-Needle Recall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`498,996` (`512k`)** | **Basalt Muse `k8v4` + SGF-512 + `O_DIRECT` Disk** | **`12.9 GiB`** *(total)* | **`14.0 MiB`** | — *(30B dense)* | **`3,528 t/s`** | **`117.9 t/s`** | `142.3 s` | **PASS (`847291` @ 424k back)** |
| **`997,796` (`1M`)** | *Basalt Muse `k8v4` + SGF-512 + `O_DIRECT` Disk* | *`13.5 GiB`* *(total)* | *`14.0 MiB`* | — *(30B dense)* | *`3,510 t/s`* | *`84.6 t/s`* | *`285.5 s`* | *Miss (1.04% KV @ `topk=128`)* |
| **`498,948` (`512k`)** | Basalt Qwen4 `k8v4` SGF-16k + `--kv-disk` (YaRN 2×) | `0.33 GiB` *(↓33× vs 10.9 GiB)* | **`33.0 MiB`** | `7,078` (`69%`) | `3,198 t/s` | **`70.2`** / **`72.9 t/s`** | `0.73 s` | **T1 PASS (`741852` @ 450k)** *(T2 quoted needle)* |
| **`498,948` (`512k`)** | Basalt `k8v5` SGF-16k + `--kv-disk` (YaRN 2×) | `0.34 GiB` *(↓32× vs 10.9 GiB)* | `35.2 MiB` | `7,067` (`69%`) | **`3,209 t/s`** | `30.9` / `72.8 t/s` | **`0.68 s`** | **T1 PASS (`741852` @ 450k)** *(T2 quoted needle)* |
| **`999,488` (`1M`)** | Basalt `k8v4` SGF-16k + `--kv-disk` (YaRN 4×) | **`0.46 GiB`** *(↓47× vs 21.8 GiB)* | **`33.0 MiB`** | **`6,998` (`68%`)** | `1,859 t/s` | `35.7` / **`46.6 t/s`** | **`0.61 s`** | **2/2 PASS (`829417` @ 900k + `517382` @ 500k)** |
| **`999,488` (`1M`)** | Basalt `k8v5` SGF-16k + `--kv-disk` (YaRN 4×) | `0.48 GiB` *(↓46× vs 21.8 GiB)* | `35.2 MiB` | `6,987` (`68%`) | **`1,861 t/s`** | `31.3` / `24.2 t/s` | `0.69 s` | **2/2 PASS (`829417` @ 900k + `517382` @ 500k)** |

<details>
<summary><b>512k & 1M Scaling Proof & 16 GB VRAM Anatomy Charts (click to expand)</b></summary>

![Basalt 1M Context Scaling on RTX 5080](assets/basalt-1m-context-rtx5080.png)

![How 35B + 1M Tokens Fit in 16 GB VRAM](assets/vram-anatomy-1m-rtx5080.png)

At **1,048,576 context** on an RTX 5080 (`16,303 MiB`), **86.5% of VRAM still holds active 35B model weights** (`6,998` hot MoE experts + base layers), while the **entire 1M context takes only `470 MiB` (`2.9%` of VRAM)** — growing by just **`+0.26 GiB` per additional million tokens**. Raw JSON: [`benchmarks/basalt_v011_512k_1m_rtx5080.json`](benchmarks/basalt_v011_512k_1m_rtx5080.json).

</details>

---

## Pick Your Engine & Mode (`256k` Primary)

```mermaid
flowchart LR
    Start(["16 GB GPU Goal"]) --> E{"Model & Context Target"}
    E -->|"35B MoE @ 256k (Primary)<br/>(Basalt + NVMe SSD)"| B1["Basalt K8V5 / K8V4 + --kv-disk<br/>0.26-0.28 GiB KV · 33-35 MiB RAM · 701-781 t/s<br/>(Optional YaRN -> 512k / 1M ceiling)"]
    E -->|"Dense 27B @ <=64k<br/>(llama.cpp daily coding)"| L1["Hadamard + Q4_0 KV<br/>3.5x less KV · 64.0 t/s · 0 extra files"]
    E -->|"Dense 27B @ 64k–128k<br/>(llama.cpp fast sparse)"| L2["D-LSA Sparse Attention<br/>1.6% KV attended · 88.8% 123k copy"]
    E -->|"Dense 27B @ 256k<br/>(llama.cpp fixed VRAM)"| L3["SGF Orbital (--sgf-orbital)<br/>13.5 MiB fixed KV · 11.2 GB total VRAM"]
```

---

## Experiment Showcase

### 1. Basalt Muse Glimmer 1.5 30B — STQ `2.50` / `3.00` / `3.50bpw` (`262k` Daily Target)

![Muse Glimmer 1.5 30B STQ 2.50 vs 3.00 vs 3.50bpw](assets/muse-250-300-350-rtx5080.png)

Auto host-mapped `token_embd` (`0.70 GiB` pinned RAM), `SGF-512 CLOCK` resident pool (`89.0–94.4%` hit rate), and `k8v4` 2-slot prompt staging alias unlock **`STQ-3.50bpw-Attn4.00`** (`15.32 GiB` file, published **BF16 KLD `0.03529` — `-28.2%` lower than Meta `NVFP4`**) on a single 16 GB RTX 5080 at full `262,144` context with `--vision dynamic` and `DFlash 2 (--spec 16)` — setting TurboLab's new coding record (**`46/50`**, `HumanEval 25/25`, `CRUXEval-O 21/25`, `164.7 t/s` @ `156.8k`). Optional `O_DIRECT` NVMe disk cuts KV host RAM to **`14.0 MiB`**, and `2.50bpw` passes **`512k`** (`498,996` tok, `117.9 t/s`).

Full report & recipes: [**`docs/MUSE_BASELINE.md`**](docs/MUSE_BASELINE.md) · Raw JSON: [`2.50bpw upgrades`](benchmarks/basalt_muse_upgrades_rtx5080.json) · [`3.00bpw`](benchmarks/basalt_muse_stq30_rtx5080.json) · [`3.50bpw`](benchmarks/basalt_muse_stq35_rtx5080.json).

---

### 2. Basalt `O_DIRECT` K8V4 / K8V5 Disk Streaming (`Qwen4-35B`, Primary `256k`, Proven to `1M`)

![Experiment 1: Basalt O_DIRECT Disk Streaming](assets/exp-basalt-1m-disk.gif)

Packs all `k8v4` (`3,264 B`: `INT8 K` + `Hadamard Q4_0 V` + `K scales`) or `k8v5` (`3,712 B`: `Q8_0 K` + `Q5_1 V`) planes inside a single **`4 KiB` `O_DIRECT` NVMe page** (`0 B` scale RAM -> `33–35 MiB` total RAM), offloads `idx_pooled` to UVA Host RAM, and locks VRAM to an overflow-proof `16,576`-cell CLOCK pool with 32 pinned SGF anchors. At **`256k`**, KV shrinks **21×** (`5.44 -> 0.26 GiB`) and freed VRAM refills with `7,118` hot MoE experts (`+64.4%` decode speed).

<details>
<summary><b>256k 8-mode benchmark dashboard & full Basalt report</b></summary>

![Basalt v0.11.0 256k Modes on RTX 5080](assets/basalt-v011-baseline-rtx5080.png)

Full methodology, 14-mode tables (`256k`, `512k`, `1M`) & recipes: [**`docs/BASALT_BASELINE.md`**](docs/BASALT_BASELINE.md) · Raw JSON: [`262k`](benchmarks/basalt_v011_rtx5080_qwen4_35b.json) · [`512k & 1M`](benchmarks/basalt_v011_512k_1m_rtx5080.json).

</details>

---

### 3. Hadamard KV Rotation + `Q4_0` vs TurboQuant (`llama.cpp`)

![Experiment 2: Hadamard KV Rotation](assets/exp-kv-hadamard.gif)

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

### 4. D-LSA Sparse Attention at 128,000 Tokens (`llama.cpp`, 62.5× Sparsity)

![Experiment 3: D-LSA 128k Sparse Attention](assets/exp-dlsa-128k.gif)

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

### 5. SGF Fixed-Memory Long Context (`llama.cpp`, `256k` in Fixed VRAM)

![Experiment 4: SGF Fixed-Memory Orbital Recall](assets/exp-sgf-orbital.gif)

Locks physical KV memory to a constant $O(1)$ budget (`13.5–167 MiB`) by compressing old tokens into Tier 1 gravitational gist wells and paging exact history to Tier 2 Orbital Memory for on-demand rehydration — achieving **3/3 (100%) recall** at `31.3k` (`0/3` for sliding window) and **`256k` context in `11.2 / 16.0 GB` VRAM** at `62.5 tok/s`.

<details>
<summary><b>SGF paper, caveats & 200-run HumanEval/CRUXEval-O chart</b></summary>

- **Semantic Gravity Fields (SGF):** [`arXiv:2612.17084`](https://arxiv.org/abs/2612.17084)

![Real-World Task Quality on RTX 5080](assets/realworld-eval-rtx5080.png)

**Caveats:** Always enable `--sgf-orbital` for exact factual recall, run with `-np 1 --no-cache-prompt`, and do not combine SGF with D-LSA in the same session. Full report: [**`docs/REALWORLD_BENCHMARKS.md`**](docs/REALWORLD_BENCHMARKS.md).

</details>

---

## Quick Start (Both Engines — `256k` Primary)

**Prerequisites:** `git`, `cmake` (3.24+), C++17/20 compiler, NVIDIA CUDA Toolkit (`nvcc`), and Python 3.10+ (for `trainer/`, `benchmarks/`, and `basalt serve`).

```bash
git clone --recurse-submodules https://github.com/spixe22/TurboLab.git
cd TurboLab
```

### Engine A — Basalt (`Qwen4-35B-A3B-NVFP4`, Primary `256k`)

```bash
cmake -S basalt -B basalt/build -DCMAKE_BUILD_TYPE=Release
cmake --build basalt/build -j$(nproc)

# Primary 256k Multi-Turn (FP16 accuracy parity, 285 MiB KV VRAM, 35 MiB host RAM)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./basalt/bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile basalt/data/profiles/qwen4exp-40x256.prof --mmap-experts \
  --kv k8v5 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 262144 --kv-pool 262144
```

<details>
<summary><b>Optional capability stress tests: 512k & 1,000,000 tokens (YaRN + NVMe O_DIRECT)</b></summary>

```bash
# 512k Context (0.33 GiB KV VRAM, 33 MiB host RAM, 7,078 VRAM experts, ~73 tok/s decode)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./basalt/bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile basalt/data/profiles/qwen4exp-40x256.prof --mmap-experts \
  --kv k8v4 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 524288 --kv-pool 524288 \
  --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144

# 1,000,000 Context (0.46 GiB KV VRAM, 33 MiB host RAM, 6,998 VRAM experts, 0.61s Turn-2)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./basalt/bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile basalt/data/profiles/qwen4exp-40x256.prof --mmap-experts \
  --kv k8v4 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 1048576 --kv-pool 1048576 \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144
```

</details>

### Engine B — `llama.cpp` (Dense GGUF Models, `32k -> 256k`)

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

# Mode 3: 256k SGF Fixed-Memory KV
./llama.cpp/build/bin/llama-server -m models/model.gguf --sgf --sgf-orbital \
  --sgf-anchor 128 --sgf-wells 384 --sgf-recalled 128 --sgf-bridge 64 --sgf-window 512 \
  -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -c 262144 -np 1 --no-cache-prompt
```

*(Optional — for `trainer/` or `benchmarks/`: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

---

## Roadmap & Repository Map

- **Completed:** Full-speed **`256k`** daily inference on 16 GB RTX 5080 across both engines + verified **`512k` & `1M`** capability ceiling on `basalt` (`k8v4`/`k8v5` `O_DIRECT` `--kv-disk`), 128k D-LSA sidecars, and execution-verified coding benchmarks.
- **Next:** CUDA `GGML_OP_TURBO_WHT` kernel for `turbo3`/`turbo4` in `llama.cpp`, faster `512k–1M` QSA prefill indexing in `basalt`, and universal D-LSA mappers across `Qwen4-MoE` / `Gemma4`.

| Folder | What's Inside |
| :--- | :--- |
| `basalt/` | Git submodule -> [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, v0.11.0 + SGF-16k + `k8v4`/`k8v5` `O_DIRECT` disk) |
| `llama.cpp/` | Git submodule -> [`spixe22/llama.cpp`](https://github.com/spixe22/llama.cpp) (`merge/turboquant-lsa-sgf`, Hadamard + D-LSA + SGF) |
| `benchmarks/` | Evaluation runners (`run_basalt_eval.py`, `run_realworld_eval.py`) & verified RTX 5080 JSON reports (`256k`, `512k`, `1M`) |
| `trainer/` | D-LSA mapper distillation, recurrent Micro-LoRA trainers, and coding eval harnesses |
| `assets/` | Clean Editorial Light trailer, experiment GIFs, and HiDPI benchmark infographics |
| `docs/` & `plans/` | Full Basalt & `llama.cpp` reports, correctness audits, and tuning guides |
| `scripts/` & `config/` | Ready-made RTX 5080 + Ryzen Zen 5 build/launch scripts and experiment configs |
