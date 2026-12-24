# Basalt v0.11.0 + TurboLab SGF-Compact & K8V4/K8V5 Streaming (`Qwen4-35B-A3B-NVFP4`)

On [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, synced to `jesdga95/basalt` `v0.11.0`), we measured a 5-mode stock baseline and implemented two TurboLab upgrades on **NVIDIA GeForce RTX 5080 (16 GB, compute 12.0)** at **`262,144` context** (`--mmap-experts`, `--expert-profile data/profiles/qwen4exp-40x256.prof`, DFlash2 ON, `reasoning_effort="none"`, `temperature=0.0`):

- **Upgrade #1 — SGF-Compact Resident Pool + CLOCK Anchor Pinning + UVA Host Indexer** (`--kv-resident 8192`, `BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1`)
- **Upgrade #2 — Streaming `--kv-resident` Support for Hybrid `k8v4`** (unrotated INT8 K + Hadamard-rotated Q4_0 V, `816 B/cell`, 22.7% smaller than INT8) alongside `k8v5` (rotated Q8_0 K + Q5_1 V, `928 B/cell`)

![Basalt v0.11.0 + TurboLab Upgrades on RTX 5080](../assets/basalt-v011-baseline-rtx5080.png)

---

## Measured Results (RTX 5080 16 GB, `262,144` Context)

- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, 40 layers: 30 Gated DeltaNet + 10 QSA sparse attention, 256 routed experts/layer top-8)
- **Raw JSON:** [`benchmarks/basalt_v011_rtx5080_qwen4_35b.json`](../benchmarks/basalt_v011_rtx5080_qwen4_35b.json)
- **Evaluator:** [`benchmarks/run_basalt_eval.py`](../benchmarks/run_basalt_eval.py)

| Mode (`262k` Context) | Context KV VRAM | Expert Slots in VRAM | Experts % VRAM | HumanEval Pass@1 | CRUXEval-O Pass@1 | Decode (HumanEval) | Decode (CRUXEval-O) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `--kv fp16` (Baseline) | `5.44 GiB` | `3,975` (`6.55 GiB`) | `39%` | **22/25 (88.0%)** | `10/25 (40.0%)` | `475.1 tok/s` | `224.4 tok/s` |
| Stock `--kv int8` | `3.17 GiB` | `5,444` (`9.00 GiB`) | `53%` | `20/25 (80.0%)` | **`12/25 (48.0%)`** | `650.0 tok/s` (`+36.8%`) | `313.4 tok/s` (`+39.6%`) |
| Stock `--kv nvfp4` *(Hadamard K)* | `1.85 GiB` | `6,155` (`10.14 GiB`) | `60%` | `18/25 (72.0%)` | `9/25 (36.0%)` | `717.0 tok/s` (`+50.9%`) | `324.9 tok/s` (`+44.8%`) |
| Stock `--kv nvfp4 --kv-resident 20480` | `0.56 GiB` | `6,937` (`11.43 GiB`) | `68%` | `19/25 (76.0%)` | `9/25 (36.0%)` | `768.6 tok/s` (`+61.8%`) | `391.3 tok/s` (`+74.3%`) |
| Stock `--kv int8 --kv-resident 20480 --kv-disk` | `0.65 GiB` | `6,880` (`11.34 GiB`) | `67%` | **22/25 (88.0%)** | `10/25 (40.0%)` | `763.3 tok/s` (`+60.7%`) | `373.4 tok/s` (`+66.4%`) |
| **TurboLab INT8 SGF-8k + HostIdx + Disk** | `0.22 GiB` (`231 MiB`) | `7,146` (`11.78 GiB`) | `70%` | `21/25 (84.0%)` | `11/25 (44.0%)` | **`781.1 tok/s` (`+64.4%`)** | `351.6 tok/s` (`+56.7%`) |
| **TurboLab K8V4 SGF-8k + HostIdx *(New)*** | **`0.20 GiB` (`202 MiB`)** | **`7,155` (`11.79 GiB`)** | **`70%`** | `21/25 (84.0%)` | `11/25 (44.0%)` | `748.1 tok/s` (`+57.5%`) | **`400.0 tok/s` (`+78.2%`)** |
| **TurboLab K8V5 SGF-8k + HostIdx *(Parity)*** | `0.21 GiB` (`211 MiB`) | `7,149` (`11.78 GiB`) | `70%` | **22/25 (88.0%)** | `10/25 (40.0%)` | `721.3 tok/s` (`+51.8%`) | `343.6 tok/s` (`+53.1%`) |

> **Key Takeaways:**
> - **All three TurboLab modes hit `32/50` combined coding score (matching FP16's `32/50`)** while shrinking Context KV VRAM **25–28×** (`5.44 GiB -> 0.20–0.22 GiB`) and expanding hot VRAM experts from **`3,975` (39%) to `7,155` (70%)**.
> - **Use `K8V4 SGF-8k`** when you want the smallest VRAM footprint (`202 MiB` KV, `7,155` hot experts), fastest CRUXEval-O (`400.0 tok/s`), and fastest ultra-long decode (`146.8 tok/s` at `156.7k` tokens, `2.14 GB` host RAM for 262k).
> - **Use `K8V5 SGF-8k`** when you want **exact FP16 task-for-task score parity** (`22/25` HumanEval + `10/25` CRUXEval-O) at `211 MiB` KV.
> - **Use `INT8 SGF-8k + --kv-disk`** when host RAM is constrained or targeting extreme NVMe-backed context (`262k+`) with peak HumanEval speed (`781.1 tok/s`).

---

## Verified Ultra-Long Needle-in-a-Haystack (`8,192` Resident Cells + DFlash2)

| Context Length | Mode (`BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1`) | Prefill Speed | Decode Speed | Exact Passkey Recall |
| :--- | :--- | :---: | :---: | :---: |
| **`55,885` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | **`12,421 tok/s`** (`4.5s`) | — | **PASS (`914728`)** |
| **`130,585` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | **`9,104 tok/s`** (`14.3s`) | `106.4 tok/s` (`89%` GPU hit) | **PASS (`682419`)** |
| **`156,696` tokens** | **`--kv k8v4 --kv-resident 8192` *(Upgrade #2)*** | `7,708 tok/s` (`20.4s`) | **`146.8 tok/s`** | **PASS (`682419`)** |
| **`156,696` tokens** | `--kv k8v5 --kv-resident 8192` | `7,715 tok/s` (`20.4s`) | `123.2 tok/s` | **PASS (`682419`)** |
| `55,885` tokens | `--kv-resident 4096` with DFlash2 `spec=8` | `12,421 tok/s` | overflow (`HTTP 503`) | *Unsafe with `spec=8`; auto-clamped to `8192` when `rows > 1`* |

---

## What Changed in `spixe22/basalt`

1. **SGF Anchor Pinning in CLOCK Eviction (`src/models/qwen4exp/kernels/kv_stream.cu`):** pins the first 32 KV blocks (`128` attention-sink / system-prompt tokens) in VRAM whenever `n_slots > 64`, preventing sink thrashing on long contexts.
2. **Row-Aware SGF-Compact Resident Floor (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_COMPACT=1`):** lowers the streaming floor from `20,480` cells to `4,096` cells (single-token decode, `rows <= 1`) or `8,192` cells (speculative DFlash2/MTP verify, `rows > 1`).
3. **UVA Host-Mapped QSA Pooled Indexer (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_HOST_INDEXER=1`):** moves the `352 MiB` (`1.41 GiB` @ 1M) FP32 `idx_pooled` table into pinned device-mapped host memory, freeing `+212` extra MoE expert slots on RTX 5080 with zero kernel regressions.
4. **Streaming `--kv-resident` for Hybrid `k8v4` (`kv_stream.hpp`, `kv_stream.cu`, `layer.hpp`, `layer.cpp`, `layer_run.cpp`, `record_qsa.cpp`, `prefill/{layout,qsa}.cpp`, `options.cpp`):** adds `kKvK8V4` 3-plane streaming runs (`k_q`, `k_scale`, `v_q4`), UVA pinned host mirrors, sparse prefill staging + bulk D2H, and folded host-pool appends across prefill, decode, and speculative verify.

### How to Run (Best 262k Recipes on 16 GB RTX 5080)

```bash
# 1. Minimum VRAM + fastest ultra-long decode (K8V4 RAM streaming: 202 MiB KV, 7,155 experts)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv k8v4 --kv-resident 8192 \
  --max-context 262144 --kv-pool 262144

# 2. Zero host-RAM KV footprint via NVMe disk backing (INT8 Disk: 231 MiB KV, 7,146 experts)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv int8 --kv-resident 8192 --kv-disk /tmp/basalt_kv_disk \
  --max-context 262144 --kv-pool 262144
```
