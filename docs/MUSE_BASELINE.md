# Muse Glimmer 1.5 30B (`STQ-2.50bpw`) — Basalt `262k` Baseline & TurboLab Upgrades (RTX 5080)

Measurements for **`Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt`** (`12.39 GiB` on disk) on **NVIDIA GeForce RTX 5080 (16 GB, compute `12.0`)** at **`262,144`** context (`--vision dynamic`, `--spec 16` DFlash 2).

![Muse Glimmer 1.5 30B TurboLab Upgrades @ 262k](../assets/muse-upgrades-rtx5080.png)

Raw JSON: [`benchmarks/basalt_muse_stq25_rtx5080.json`](../benchmarks/basalt_muse_stq25_rtx5080.json) · [`benchmarks/basalt_muse_upgrades_rtx5080.json`](../benchmarks/basalt_muse_upgrades_rtx5080.json).

## Architecture Summary

- **52 dense layers** (`n_embd=6656`, `n_head=32`, `n_kv=2`, `head_dim=128`)
- **39 sliding-window layers** (ring `4,096`, window `2,048`, NeoX RoPE)
- **13 global attention layers** (every 4th layer: `3, 7, ..., 51`, **no RoPE**, **dense GQA** — no QSA indexer)

## TurboLab Upgrades Implemented in `spixe22/basalt`

1. **Hybrid `k8v4` KV (`INT8 K` + `NVFP4 V`, `416 B/cell`):** Exact `INT8` keys + `NVFP4` values on the 13 global layers (window rings stay `fp16`). Saves **`-306 MiB` VRAM** vs `int8` and hits a new best **`45/50 (90%)`** coding score.
2. **Quest-Sparse128 (`BASALT_MUSE_SPARSE=1`):** Per-channel FP16 `(k_min, k_max)` bounds per `64`-token block (`+52 MiB` VRAM across all 13 global layers at `262k`, CUDA-graph-safe). Attends to **2 anchor + 128 scored + 32 recent blocks (`162 / 2,451 = 6.6%` of global KV)** without diluting single-token needles.
3. **Compact Sparse Host PCIe Streaming (`stage_host_kv_sparse`):** In `--kv-resident host` mode with `BASALT_MUSE_SPARSE=1`, copies **only the 162 selected blocks (`~53 MiB/step` instead of `808–1,350 MiB/step` — `15×–25×` less PCIe traffic)** contiguously into VRAM staging.

## Full `262,144` Results (RTX 5080, 16 GB)

| Mode (`max_context=262,144`, `--spec 16`) | Placement | VRAM | HumanEval (25) | CRUXEval-O (25) | Score | HE / CX Decode | `156.8k` 2-Turn Needle | `156.8k` T1 / T2 Decode | T2 Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k8v4` + Quest-Sparse128** | VRAM | `14,163 MiB` | **`25/25`** | **`20/25`** | **`45/50`** | `390.0` / `375.8 t/s` | **2/2 PASS** | **`151.1`** / **`126.4 t/s`** | `0.83 s` |
| **`int8` + Quest-Sparse128** | VRAM | `14,469 MiB` | **`25/25`** | `19/25` | `44/50` | `399.1` / `365.6 t/s` | **2/2 PASS** | `150.0` / `116.4 t/s` | **`0.74 s`** |
| **`k8v4` + Quest-Sparse128** | Host PCIe | `13,085 MiB` | `24/25` | **`20/25`** | `44/50` | `389.7` / `368.5 t/s` | **2/2 PASS** | `136.8` / `115.1 t/s` | `0.85 s` |
| **`int8` + Quest-Sparse128** | Host PCIe | **`12,719 MiB`** | **`25/25`** | `19/25` | `44/50` | `100.7` / `131.6 t/s` | **2/2 PASS** | **`138.0`** / `93.0 t/s` | `0.80 s` |
| `k8v4` Dense (TurboLab) | VRAM | `14,111 MiB` | **`25/25`** | **`20/25`** | **`45/50`** | `393.4` / **`378.9 t/s`** | **2/2 PASS** | `98.8` / `86.8 t/s` | `0.89 s` |
| `k8v4` Dense (TurboLab) | Host PCIe | `13,033 MiB` | **`25/25`** | **`20/25`** | **`45/50`** | `391.3` / `374.8 t/s` | **2/2 PASS** | `81.7` / `72.1 t/s` | `0.98 s` |
| `int8` Dense (Baseline) | VRAM | `14,417 MiB` | `25/25` | `19/25` | `44/50` | **`403.1`** / `368.8 t/s` | **2/2 PASS** | `118.5` / `76.8 t/s` | `0.84 s` |
| `fp8` Dense (Baseline) | VRAM | `14,307 MiB` | `25/25` | `19/25` | `44/50` | `396.2` / `376.5 t/s` | **2/2 PASS** | `104.4` / `71.1 t/s` | `0.83 s` |
| `nvfp4` Dense (Baseline) | VRAM | `13,695 MiB` | `25/25` | `19/25` | `44/50` | `381.6` / `359.7 t/s` | **2/2 PASS** | `118.8` / `69.0 t/s` | `0.86 s` |
| `fp16` Dense (`--spec 0`, solo) | VRAM | `13,789 MiB` | `25/25` | `19/25` | `44/50` | `73.6` / `77.6 t/s` | **2/2 PASS** | `62.7` / `62.8 t/s` | `0.86 s` |

## Usage

```bash
# Best All-VRAM 262k (45/50 coding, 151.1 / 126.4 t/s @ 156.8k)
BASALT_MUSE_SPARSE=1 BASALT_MUSE_SPARSE_TOPK=128 \
  ./bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt \
  --max-context 262144 --kv-pool 262144 --kv k8v4 --spec 16 --vision dynamic

# Best Low-VRAM Host PCIe 262k (12.4–12.8 GiB VRAM, +67–69% faster @ 156.8k)
BASALT_MUSE_SPARSE=1 BASALT_MUSE_SPARSE_TOPK=128 \
  ./bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt \
  --max-context 262144 --kv-pool 262144 --kv k8v4 --kv-resident host --spec 16 --vision dynamic
```
