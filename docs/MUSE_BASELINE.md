# Muse Glimmer 1.5 30B (`STQ-2.50bpw`) — Basalt `262k` Baseline, SGF-512 CLOCK & `O_DIRECT` Disk (RTX 5080)

Measurements for **`Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt`** (`12.39 GiB` on disk) on **NVIDIA GeForce RTX 5080 (16 GB, compute `12.0`)** at **`262,144`** primary context (plus **`512k` / `1M`** capability ceiling via `BASALT_MUSE_EXTEND_CTX=1`, `--vision dynamic`, `--spec 16` DFlash 2).

![Muse Glimmer 1.5 30B SGF-512 CLOCK & O_DIRECT Disk](../assets/muse-upgrades-rtx5080.png)

Raw JSON: [`basalt_muse_stq25_rtx5080.json`](../benchmarks/basalt_muse_stq25_rtx5080.json) · [`basalt_muse_upgrades_rtx5080.json`](../benchmarks/basalt_muse_upgrades_rtx5080.json) · [`basalt_muse_sgf_512k_rtx5080.json`](../benchmarks/basalt_muse_sgf_512k_rtx5080.json).

## Architecture Summary

- **52 dense layers** (`n_embd=6656`, `n_head=32`, `n_kv=2`, `head_dim=128`)
- **39 sliding-window layers** (ring `4,096`, window `2,048`, NeoX RoPE)
- **13 global attention layers** (every 4th layer: `3, 7, ..., 51`, **no RoPE**, **dense GQA** — no QSA indexer)

## TurboLab Upgrades Implemented in `spixe22/basalt`

1. **Hybrid `k8v4` KV (`INT8 K` + `NVFP4 V`, `416 B/cell`):** Exact `INT8` keys + `NVFP4` values on the 13 global layers (window rings stay `fp16`). Saves **`-306 MiB` VRAM** vs `int8` and hits **`45/50 (90%)`** coding score.
2. **Quest-Sparse128 (`BASALT_MUSE_SPARSE=1`):** Per-channel FP16 `(k_min, k_max)` bounds per `64`-token block (`+52 MiB` VRAM @ `262k`, CUDA-graph-safe). Attends to **2 anchor + 128 scored + 32 recent blocks (`162 / 2,451 = 6.6%` of global KV)**.
3. **SGF-512 CLOCK Resident Pool + Anchor Pinning (`BASALT_MUSE_SGF=1`):** Fixed `512`-slot (`32,768`-token) VRAM block pool per global layer with CLOCK eviction, epoch pinning, and Anchor Pinning (`sgf_cache.cu`). Measured **`89.5%` avg hit rate (`L07 = 94.4%`)** on `156.8k`, practically matching All-VRAM (`149.0 / 124.2` vs `151.1 / 126.4 t/s`) while saving **`-1.12 GiB` VRAM**!
4. **`O_DIRECT` NVMe `--kv-disk` (`BASALT_MUSE_KV_DISK=<DIR>`):** 13 unlinked sparse `DirectFile`s with `4 KiB`-aligned `64`-token `[K|V]` blocks (`28,672 B` for `k8v4`). Cuts host KV RAM from **`1.32 GiB -> 14.0 MiB` (`96×` less!)** and unlocks **`512k`** (`498,996` tok **PASS**) and **`1M`** (`997,796` tok) in `< 13.6 GiB` VRAM.

## Full `262,144` Results (RTX 5080, 16 GB)

| Mode (`max_context=262,144`, `--spec 16`) | Placement | VRAM | HumanEval (25) | CRUXEval-O (25) | Score | HE / CX Decode | `156.8k` 2-Turn Needle | `156.8k` T1 / T2 Decode | Hit% / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k8v4` + SGF-512 CLOCK** | **Host PCIe** | **`13,293 MiB`** | **`25/25`** | **`20/25`** | **`45/50`** | `398.4` / `378.6 t/s` | **2/2 PASS** | **`149.0` / `124.2 t/s`** | **`89.5%` hit** (`L07 94.4%`) |
| **`int8` + SGF-512 CLOCK** | **Host PCIe** | **`12,979 MiB`** | **`25/25`** | `19/25` | `44/50` | **`405.5`** / `356.9 t/s` | **2/2 PASS** | `144.8` / `114.3 t/s` | **`89.2%` hit** (`L07 94.5%`) |
| **`k8v4` + SGF-512 + `O_DIRECT` Disk** | **NVMe (14 MiB RAM)** | **`12,939 MiB`** | **`25/25`** | **`20/25`** | **`45/50`** | `316.6` / `297.9 t/s` | **2/2 PASS** | `94.7` / `110.6 t/s` | Exact dense pp (`1,971 t/s`) |
| `k8v4` + SGF-512 + Disk `SparsePrefill` | NVMe (14 MiB RAM) | `12,939 MiB` | `25/25` | `20/25` | `45/50` | `318.7` / `296.1 t/s` | T1 PASS / T2 FAIL* | `134.4` / `102.8 t/s` | **`3,557 t/s` pp** (`8.5 GiB` reads) |
| **`k8v4` + Quest-Sparse128** | All-VRAM | `14,163 MiB` | **`25/25`** | **`20/25`** | **`45/50`** | `390.0` / `375.8 t/s` | **2/2 PASS** | **`151.1` / `126.4 t/s`** | `6.6%` global KV |
| `int8` + Quest-Sparse128 | All-VRAM | `14,469 MiB` | `25/25` | `19/25` | `44/50` | `399.1` / `365.6 t/s` | **2/2 PASS** | `150.0` / `116.4 t/s` | `6.6%` global KV |
| `k8v4` + Quest-Sparse128 (no CLOCK) | Host PCIe | `13,085 MiB` | `24/25` | `20/25` | `44/50` | `389.7` / `368.5 t/s` | **2/2 PASS** | `136.8` / `115.1 t/s` | Re-copies 162 blks/step |
| `k8v4` Dense | All-VRAM | `14,111 MiB` | `25/25` | `20/25` | `45/50` | `393.4` / **`378.9 t/s`** | **2/2 PASS** | `98.8` / `86.8 t/s` | Baseline hybrid |
| `k8v4` Dense | Host PCIe | `13,033 MiB` | `25/25` | `20/25` | `45/50` | `391.3` / `374.8 t/s` | **2/2 PASS** | `81.7` / `72.1 t/s` | PCIe-bound |
| `int8` Dense (Stock Baseline) | All-VRAM | `14,417 MiB` | `25/25` | `19/25` | `44/50` | `403.1` / `368.8 t/s` | **2/2 PASS** | `118.5` / `76.8 t/s` | Stock |
| `fp8` Dense (Stock Baseline) | All-VRAM | `14,307 MiB` | `25/25` | `19/25` | `44/50` | `396.2` / `376.5 t/s` | **2/2 PASS** | `104.4` / `71.1 t/s` | Stock |
| `nvfp4` Dense (Stock Baseline) | All-VRAM | `13,695 MiB` | `25/25` | `19/25` | `44/50` | `381.6` / `359.7 t/s` | **2/2 PASS** | `118.8` / `69.0 t/s` | Stock |
| `fp16` Dense (`--spec 0`, solo) | All-VRAM | `13,789 MiB` | `25/25` | `19/25` | `44/50` | `73.6` / `77.6 t/s` | **2/2 PASS** | `62.7` / `62.8 t/s` | Stock |

*\*Honest note: `BASALT_MUSE_DISK_SPARSE_PREFILL=1` boosts `156.8k` prefill to `3,557 t/s` (`8.2×` fewer NVMe reads), but dropped the 50%-depth needle on Turn 2; it is **OFF by default** for `262k`.*

## Extended Context Ceiling (`512k` & `1M` via `O_DIRECT` Disk)

Because Muse's 13 global layers use **NoPE (`rot = 0`)** and the 39 SWA layers stay inside a fixed `2,048`-token window, `BASALT_MUSE_EXTEND_CTX=1` extends context past `262,144` with zero RoPE/YaRN changes:

| Context Ceiling | Mode (`BASALT_MUSE_KV_DISK`, `SparsePrefill=1`) | VRAM | Host Bounce RAM | Prompt Tokens | Prefill | Decode | Wall | Needle Recall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`524,288` (`512k`)** | `k8v4` + SGF-512 + `O_DIRECT` Disk | **`13,249 MiB`** | **`14.0 MiB`** | `498,996` | **`3,527.6 t/s`** | **`117.9 t/s`** | `142.3 s` | **PASS (`847291` @ 424k back)** |
| **`1,048,576` (`1M`)** | `k8v4` + SGF-512 + `O_DIRECT` Disk | `13,867 MiB` | **`14.0 MiB`** | `997,796` | **`3,509.7 t/s`** | `84.6 t/s` | `285.5 s` | Miss* *(1.04% KV attended, `topk=128`)* |

*\*At `997,796` tokens, `topk=128` attends to only `1.04%` of global KV; increasing `BASALT_MUSE_SPARSE_TOPK` to `512+` is recommended for `1M` recall experiments.*

## STQ-3.00bpw-Attn3.50 vs STQ-2.50bpw-Attn3.00 (`16 GB` RTX 5080)

![Muse Glimmer 1.5 30B STQ-2.50bpw vs STQ-3.00bpw](../assets/muse-250-vs-300-rtx5080.png)

Raw JSON: [`basalt_muse_stq30_rtx5080.json`](../benchmarks/basalt_muse_stq30_rtx5080.json).

Stock All-VRAM **`3.00bpw-Attn3.50`** (`13.86 GiB` on disk) **refuses to load** at `262,144` context (`needs 2,877 MiB, 2,745 MiB available` — **`132 MiB` short**). TurboLab **SGF-512 CLOCK** and **`O_DIRECT` Disk** unlock it cleanly with **`1.45–1.76 GiB` free VRAM**:

| Pack & Mode (`262,144` ctx, `--spec 16`, `--vision dynamic`) | VRAM | HumanEval (25) | CRUXEval-O (25) | Score | HE / CX Decode | `156.8k` 2-Turn Needle | `156.8k` T1 / T2 | T2 Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3.00bpw` `int8` + SGF-512 CLOCK Host** | **`14,505 MiB`** | **`25/25`** | **`20/25`** | **`45/50`** | `380.3` / `371.4 t/s` | **2/2 PASS** | **`172.6`** / `111.8 t/s` | **`0.75 s`** |
| **`3.00bpw` `k8v4` + SGF-512 CLOCK Host** | `14,563 MiB`* | **`25/25`** | **`20/25`** | **`45/50`** | `384.5` / `372.5 t/s` | **2/2 PASS** | `142.1` / `109.9 t/s` | `0.84 s` |
| **`3.00bpw` `k8v4` + SGF-512 + `O_DIRECT` Disk** | **`14,465 MiB`** | **`25/25`** | **`20/25`** | **`45/50`** | `310.9` / `299.0 t/s` | **2/2 PASS** | `111.0` / `92.2 t/s` | `80.8 s` *(re-pp)* |
| *`3.00bpw` `k8v4` All-VRAM (no SGF)* | *`14,917 MiB`** *(was OOM -132M)* | — | — | — | — | *Now fits w/ `token_embd` map* | — | — |
| `3.00bpw` `k8v4` Disk `524k` (`498,996` tok, `SparsePrefill`) | `14,775 MiB` | — | — | — | — | *Miss (`topk=128`)* | `3,515 pp` / `94.4 dec` | `142.9 s` |

*\*VRAM re-measured on `spixe22/basalt 9bea8858a` (`k8v4` prompt alias saved `-256 MiB` vs `14,819 MiB`; auto `0.70 GiB` `token_embd` host-map unlocked `3.00bpw` `k8v4` All-VRAM at `14,917 MiB`).*

## STQ-3.50bpw-Attn4.00 vs 3.00bpw vs 2.50bpw (`16 GB` RTX 5080, `262k`)

![Muse Glimmer 1.5 30B STQ 2.50 vs 3.00 vs 3.50bpw](../assets/muse-250-300-350-rtx5080.png)

Raw JSON: [`basalt_muse_stq35_rtx5080.json`](../benchmarks/basalt_muse_stq35_rtx5080.json).

Two small upgrades in `spixe22/basalt` make **`STQ-3.50bpw-Attn4.00`** (`15.32 GiB` on disk, `11.93 GiB` text weights, published **417-conversation BF16 KLD `0.03529`**, **`-28.2%` lower than Meta's official `NVFP4` `0.04911`**) fit comfortably on a single `16 GB` RTX 5080 at full `262,144` context with `--vision dynamic` and **`DFlash 2 (--spec 16)`**:

1. **Auto host-mapped `token_embd` + `LayerSlab` packing (ported from upstream `7b8f2a36f`):** On tight single-card loads, `token_embd.weight` (`0.70 GiB` NVFP4) moves transparently into `cudaHostAllocMapped` pinned host RAM (`weights: 12.97 GiB on card + 0.70 GiB in pinned RAM`). Solo mode (`--spec 0`) keeps `token_embd` on card automatically (`11.93 GiB` weights, `13,823 MiB` total VRAM). This also unblocks **`3.00bpw` `k8v4` All-VRAM** (`14,917 MiB`, previously `-132 MiB` short).
2. **`k8v4` 2-slot prompt staging alias (`host_vmm_alias_bytes`):** Matches `int8`'s zero-extra-staging path, cutting **`3.00bpw` `k8v4` SGF-512 Host** from `14,819 -> 14,563 MiB` (**`-256 MiB`**) and keeping `3.50bpw` `k8v4` within `+60 MiB` of `int8`.

| Pack & Mode (`262,144` ctx, `--vision dynamic`) | `token_embd` | VRAM | HumanEval (25) | CRUXEval-O (25) | Score | HE / CX Decode | `156.8k` 2-Turn Needle | `156.8k` T1 / T2 | T2 Wall | SGF Hit% (avg / L07) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3.50bpw` `int8` + SGF-512 Host (`--spec 16`)** | Mapped `0.70 GiB` | **`15,247 MiB`** | **`25/25`** | **`21/25`** | **`46/50`** | `367.5` / `326.7 t/s` | **2/2 PASS** | **`164.7`** / `106.1 t/s` | **`0.77 s`** | `89.0%` / `94.2%` |
| **`3.50bpw` `k8v4` + SGF-512 Host (`--spec 16`)** | Mapped `0.70 GiB` | `15,307 MiB` | **`25/25`** | `20/25` | `45/50` | `357.1` / **`334.8 t/s`** | **2/2 PASS** | `134.8` / `105.5 t/s` | `0.85 s` | `89.2%` / `94.4%` |
| **`3.50bpw` `k8v4` + SGF-512 + `O_DIRECT` Disk (`--spec 16`)** | Mapped `0.70 GiB` | **`15,209 MiB`** | **`25/25`** | **`21/25`** | **`46/50`** | `293.2` / `273.9 t/s` | **2/2 PASS** | `104.8` / `87.8 t/s` | `80.8 s` *(re-pp)* | `81.1%` / `89.3%` |
| **`3.50bpw` `int8` + SGF-512 Host Solo (`--spec 0`)** | **On-card** | **`13,823 MiB`** | **`25/25`** | **`21/25`** | **`46/50`** | `63.3` / `66.7 t/s` | **2/2 PASS** | `64.4` / `65.3 t/s` | `0.88 s` | **`94.4%` / `97.4%`** |

*Note on coding sample size: `50` tasks (`25 HumanEval` + `25 CRUXEval-O`) only separate `2.50bpw` (`45/50`), `3.00bpw` (`45/50`), and `3.50bpw` (`46/50`) by 1 task. The published 417-conversation HF BF16 Quality-Suite v2 captures the much larger quality gap: KLD `0.12007` (`2.50bpw`) -> `0.06378` (`3.00bpw`, `-46.9%`) -> **`0.03529` (`3.50bpw`, `-70.6%` vs `2.50bpw`, `-28.2%` vs Meta `NVFP4` `0.04911`)**, Top-1 `89.61% -> 92.43% -> 94.27%`, PPL-ratio `1.1404 -> 1.0689 -> 1.0386`.*

## Usage

```bash
# Highest Quality @ 262k (3.50bpw: 46/50, KLD 0.03529, 164.7 / 106.1 t/s @ 156.8k, 14.89 GiB VRAM)
BASALT_MUSE_SGF=1 BASALT_MUSE_SGF_SLOTS=512 BASALT_MUSE_SPARSE_TOPK=128 \
  ./bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt \
  --max-context 262144 --kv-pool 262144 --kv int8 --kv-resident host --spec 16 --vision dynamic
```

```bash
# Recommended Daily Driver @ 262k (45/50 coding, 149.0 / 124.2 t/s @ 156.8k, 13.0 GiB VRAM, 89.5% CLOCK hit)
BASALT_MUSE_SGF=1 BASALT_MUSE_SGF_SLOTS=512 BASALT_MUSE_SPARSE_TOPK=128 \
  ./bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt \
  --max-context 262144 --kv-pool 262144 --kv k8v4 --kv-resident host --spec 16 --vision dynamic

# Low-RAM / 512k O_DIRECT NVMe Mode (14.0 MiB host bounce RAM, 12.6–12.9 GiB VRAM)
BASALT_MUSE_KV_DISK=~/.cache/basalt_kv_disk BASALT_MUSE_EXTEND_CTX=1 BASALT_MUSE_DISK_SPARSE_PREFILL=1 \
  BASALT_MUSE_SGF_SLOTS=512 BASALT_MUSE_SPARSE_TOPK=128 \
  ./bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt \
  --max-context 524288 --kv-pool 524288 --kv k8v4 --spec 16 --vision dynamic
```
