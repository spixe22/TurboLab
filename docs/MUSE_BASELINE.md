# Muse Glimmer 1.5 30B (`STQ-2.50bpw`) — Basalt `262k` Baseline (RTX 5080)

Baseline measurements for **`Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt`** (`12.39 GiB` on disk) running on stock **`jesdga95/basalt` (`05f3aae7a`)** on **NVIDIA GeForce RTX 5080 (16 GB, compute `12.0`)** at **`262,144`** context (`--vision dynamic`).

Raw JSON: [`benchmarks/basalt_muse_stq25_rtx5080.json`](../benchmarks/basalt_muse_stq25_rtx5080.json).

## Architecture Summary

- **52 dense layers** (`n_embd=6656`, `n_head=32`, `n_kv=2`, `head_dim=128`)
- **39 sliding-window layers** (ring `4,096`, window `2,048`, NeoX RoPE)
- **13 global attention layers** (every 4th layer: `3, 7, ..., 51`, **no RoPE**, **dense GQA** — no QSA indexer)
- Built-in KV formats: `fp16` (`512 B/cell`), `fp8` (`256 B/cell`), `int8` (`272 B/cell`), `nvfp4` (`144 B/cell`, global layers only; window rings stay `fp16`).

## All-VRAM `262,144` Baseline (Post-Reboot, `85 MiB` Idle VRAM)

| Mode (`max_context=262,144`) | VRAM Used | Free VRAM | HumanEval (25) | CRUXEval-O (25) | Combined | Avg Decode (HE / CX) | `156.8k` 2-Turn Needle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`int8` All-VRAM + DFlash 2 (`--spec 16`)** | `14,417 MiB` | `1.84 GiB` | **`25/25 (100%)`** | **`19/25 (76%)`** | **`44/50 (88%)`** | **`403.1` / `368.8 t/s`** | **2/2 PASS** (`2,501 pp` / `118.5` / `76.8 t/s`, T2 `0.84s`) |
| **`fp8` All-VRAM + DFlash 2 (`--spec 16`)** | `14,307 MiB` | `1.95 GiB` | **`25/25 (100%)`** | **`19/25 (76%)`** | **`44/50 (88%)`** | `396.2` / **`376.5 t/s`** | **2/2 PASS** (`2,475 pp` / `104.4` / `71.1 t/s`, T2 `0.83s`) |
| **`nvfp4` All-VRAM + DFlash 2 (`--spec 16`)** | **`13,695 MiB`** | **`2.55 GiB`** | **`25/25 (100%)`** | **`19/25 (76%)`** | **`44/50 (88%)`** | `381.6` / `359.7 t/s` | **2/2 PASS** (`2,499 pp` / **`118.8`** / `69.0 t/s`, T2 `0.86s`) |
| **`fp16` All-VRAM (`--spec 0`, solo)** | `13,789 MiB` | `2.46 GiB` | **`25/25 (100%)`** | **`19/25 (76%)`** | **`44/50 (88%)`** | `73.6` / `77.6 t/s` | **2/2 PASS** (`2,521 pp` / `62.7` / `62.8 t/s`, T2 `0.86s`) |

## Key Bottleneck Found (Why Upgrades Are Needed)

1. **No hybrid `k8v4` (`INT8 K` + `NVFP4 V`):** Stock `museglimmer` only offers `int8` (`272 B/cell`, `14,417 MiB` VRAM) or `nvfp4` (`144 B/cell`, `13,695 MiB` VRAM). `k8v4` (`208 B/cell`) preserves exact `INT8` keys while halving value bandwidth and size.
2. **Dense global attention bottleneck at `156k–262k`:** Because the 13 global layers perform full dense GQA with no sparse selection, DFlash 2 decode drops from **`403.1 t/s`** (short context) to **`118.5 t/s`** in VRAM (`-70.6%`) and **`81.8 t/s`** in `--kv-resident host` mode over PCIe (`nvfp4` host hits `106.5 t/s` by halving PCIe bytes).
3. **No `O_DIRECT` `--kv-disk` for `512k–1M`:** Stock `museglimmer` only supports `--kv-resident 0` or `--kv-resident host`. Adding `O_DIRECT` disk streaming keeps host RAM flat at `~33 MiB` even at `512k–1M` (`int8` = `6.90 GiB`, `nvfp4` = `3.66 GiB` @ `1M`).

## Planned TurboLab Upgrades (`spixe22/basalt`)

1. **`k8v4` hybrid KV (`INT8 K` + `NVFP4 V`, `208 B/cell`)** in `src/models/museglimmer/`.
2. **Sparse selection / resident window (SGF / D-LSA)** for the 13 global attention layers to remove the dense/PCIe bottleneck at `156k–262k`.
3. **Self-contained `O_DIRECT` `--kv-disk`** for `museglimmer` to unlock `512k–1M` with minimal host RAM.
