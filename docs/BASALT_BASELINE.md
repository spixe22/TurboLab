# Basalt v0.11.0 + TurboLab SGF-Compact & K8V4/K8V5 Disk Streaming (`Qwen4-35B-A3B-NVFP4`)

On [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, synced to `jesdga95/basalt` `v0.11.0`), we measured a 5-mode stock baseline and implemented three TurboLab upgrades on **NVIDIA GeForce RTX 5080 (16 GB, compute 12.0)** at **`262,144` context** (`--mmap-experts`, `--expert-profile data/profiles/qwen4exp-40x256.prof`, DFlash2 ON, `reasoning_effort="none"`, `temperature=0.0`):

- **Upgrade #1 — SGF-Compact Resident Pool + CLOCK Anchor Pinning + UVA Host Indexer** (`BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1`)
- **Upgrade #2 — Streaming `--kv-resident` Support for Hybrid `k8v4`** (unrotated INT8 K + Hadamard-rotated Q4_0 V, `816 B/cell`, 22.7% smaller than INT8) alongside `k8v5` (rotated Q8_0 K + Q5_1 V, `928 B/cell`)
- **Upgrade #3 — Self-Contained `O_DIRECT` `--kv-disk` Support for `k8v4` and `k8v5`** (packs ALL planes + scales inside a single `4096 B` NVMe page: **`33.0 MiB` (`k8v4`) / `35.2 MiB` (`k8v5`)** total host RAM ring+buffers, **0 B** per-layer scale tables, **32/32 bit-exact** parity vs RAM streaming, and an overflow-proof `16,576`-cell disk floor for 8-row speculative verify windows)

![Basalt 1M Context Scaling on RTX 5080](../assets/basalt-1m-context-rtx5080.png)

![Basalt v0.11.0 + TurboLab Upgrades on RTX 5080](../assets/basalt-v011-baseline-rtx5080.png)

---

## Measured Results (RTX 5080 16 GB, `262,144` Context)

- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, 40 layers: 30 Gated DeltaNet + 10 QSA sparse attention, 256 routed experts/layer top-8)
- **Raw JSON:** [`benchmarks/basalt_v011_rtx5080_qwen4_35b.json`](../benchmarks/basalt_v011_rtx5080_qwen4_35b.json)
- **Evaluator:** [`benchmarks/run_basalt_eval.py`](../benchmarks/run_basalt_eval.py)

| Mode (`262k` Context) | Context KV VRAM | Host KV RAM | Expert Slots in VRAM | HumanEval Pass@1 | CRUXEval-O Pass@1 | Decode (HumanEval) | Decode (CRUXEval-O) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `--kv fp16` (Baseline) | `5.44 GiB` | `0` | `3,975` (`39%`) | **22/25 (88.0%)** | `10/25 (40.0%)` | `475.1 tok/s` | `224.4 tok/s` |
| Stock `--kv int8` | `3.17 GiB` | `0` | `5,444` (`53%`) | `20/25 (80.0%)` | **`12/25 (48.0%)`** | `650.0 tok/s` (`+36.8%`) | `313.4 tok/s` (`+39.6%`) |
| Stock `--kv nvfp4` *(Hadamard K)* | `1.85 GiB` | `0` | `6,155` (`60%`) | `18/25 (72.0%)` | `9/25 (36.0%)` | `717.0 tok/s` (`+50.9%`) | `324.9 tok/s` (`+44.8%`) |
| Stock `--kv nvfp4 --kv-resident 20480` | `0.56 GiB` | `~1.5 GiB` | `6,937` (`68%`) | `19/25 (76.0%)` | `9/25 (36.0%)` | `768.6 tok/s` (`+61.8%`) | `391.3 tok/s` (`+74.3%`) |
| Stock `--kv int8 --kv-resident 20480 --kv-disk` | `0.65 GiB` | `118 MiB` | `6,880` (`67%`) | **22/25 (88.0%)** | `10/25 (40.0%)` | `763.3 tok/s` (`+60.7%`) | `373.4 tok/s` (`+66.4%`) |
| **TurboLab INT8 SGF-8k + Disk** | `0.22 GiB` (`231 MiB`) | `118 MiB` | `7,146` (`70%`) | `21/25 (84.0%)` | `11/25 (44.0%)` | **`781.1 tok/s` (`+64.4%`)** | `351.6 tok/s` (`+56.7%`) |
| **TurboLab K8V4 SGF-8k (RAM)** | **`0.20 GiB` (`202 MiB`)** | `2.14 GiB` | **`7,155` (`70%`)** | `21/25 (84.0%)` | `11/25 (44.0%)` | `748.1 tok/s` (`+57.5%`) | **`400.0 tok/s` (`+78.2%`)** |
| **TurboLab K8V5 SGF-8k (RAM)** | `0.21 GiB` (`211 MiB`) | `2.43 GiB` | `7,149` (`70%`) | **22/25 (88.0%)** | `10/25 (40.0%)` | `721.3 tok/s` (`+51.8%`) | `343.6 tok/s` (`+53.1%`) |
| **TurboLab K8V4 SGF-16k + Disk *(New)*** | `0.26 GiB` (`267 MiB`) | **`33.0 MiB`** | `7,118` (`70%`) | `19/25 (76.0%)*` | `11/25 (44.0%)` | `737.3 tok/s` (`+55.2%`) | `386.5 tok/s` (`+72.2%`) |
| **TurboLab K8V5 SGF-16k + Disk *(New)*** | `0.28 GiB` (`285 MiB`) | **`35.2 MiB`** | `7,108` (`69%`) | **22/25 (88.0%)** | `10/25 (40.0%)` | `701.6 tok/s` (`+47.7%`) | `338.7 tok/s` (`+50.9%`) |

*\*At fixed expert placement (`--expert-cache 6000`), `int8`, `k8v4`, and `k8v5` all achieve **32/32 exact bit-for-bit token parity** between RAM streaming and `--kv-disk`; `k8v4` disk HumanEval variance comes from adaptive MoE expert swapping after the 156.7k warm-up.*

> **Key Takeaways:**
> - **`K8V5 SGF-16k + --kv-disk`** is the **all-round champion for multi-turn ultra-long context (`262k–1M`)**: exact FP16 coding parity (`22/25` HumanEval + `10/25` CRUXEval-O), only **`285 MiB` KV VRAM** + **`35.2 MiB` host RAM** (**69× less host RAM** than RAM streaming, **3.4× less** than `int8 --kv-disk`), mathematically overflow-proof on 8-row speculative verify windows, and **0.19s Turn-2 latency at `156.7k` tokens (`101.9 tok/s`)**.
> - **`K8V4 SGF-16k + --kv-disk`** gives the **smallest total RAM + VRAM disk footprint** (`267 MiB` KV VRAM + **`33.0 MiB` host RAM**, `7,118` hot VRAM experts, `386.5 tok/s` CRUXEval-O, **`130.4 tok/s` at `156.7k` tokens** + `0.22s` Turn-2 recall).

---

## Verified Ultra-Long Needle-in-a-Haystack (Single- & Multi-Turn + DFlash2)

| Context Length | Mode (`BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1`) | Prefill Speed | Turn-1 Decode | Turn-2 Multi-Turn Recall | Exact Passkey Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`55,885` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | `12,421 tok/s` (`4.5s`) | — | — | **PASS (`914728`)** |
| **`130,585` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | `9,104 tok/s` (`14.3s`) | `106.4 tok/s` | — | **PASS (`682419`)** |
| **`156,696` tokens** | `--kv k8v4 --kv-resident 8192` (RAM) | `7,708 tok/s` (`20.4s`) | **`146.8 tok/s`** | — | **PASS (`682419`)** |
| **`156,696` tokens** | `--kv k8v5 --kv-resident 8192` (RAM) | `7,715 tok/s` (`20.4s`) | `123.2 tok/s` | — | **PASS (`682419`)** |
| **`156,702 -> 156,747`** | **`--kv k8v4 --kv-resident 16576 --kv-disk` *(New)*** | `7,181 tok/s` (`21.8s`) | `130.4 tok/s` | **PASS `395104` in `0.22s` (`75.5 t/s`)** | **2/2 PASS** |
| **`156,702 -> 156,747`** | **`--kv k8v5 --kv-resident 16576 --kv-disk`** | `7,241 tok/s` (`21.6s`) | `96.7 tok/s` | **PASS `395104` in `0.19s` (`101.9 t/s`)** | **2/2 PASS** |
| **`498,903 -> 498,948` (`512k`)** | **`--kv k8v4 --kv-resident 16576 --kv-disk` (YaRN 2×, NVMe)** | `3,198 tok/s` (`156.2s`) | **`70.2 tok/s`** | `0.73s` (`72.9 t/s`, quoted needle verbatim) | **Turn-1 PASS (`741852` @ 450k back)** |
| **`498,903 -> 498,948` (`512k`)** | **`--kv k8v5 --kv-resident 16576 --kv-disk` (YaRN 2×, NVMe)** | `3,209 tok/s` (`155.8s`) | `30.9 tok/s` | `0.68s` (`72.8 t/s`, quoted needle verbatim) | **Turn-1 PASS (`741852` @ 450k back)** |
| **`999,443 -> 999,488` (`1M`)** | **`--kv k8v4 --kv-resident 16576 --kv-disk` (YaRN 4×, NVMe)** | `1,859 tok/s` (`537.9s`) | **`35.7 tok/s`** | **PASS `517382` in `0.61s` (`46.6 t/s`, 93.4% hit)** | **2/2 PASS (`829417` @ 900k back + `517382` @ 500k back)** |
| **`999,443 -> 999,488` (`1M`)** | **`--kv k8v5 --kv-resident 16576 --kv-disk` (YaRN 4×, NVMe)** | `1,861 tok/s` (`537.4s`) | `31.3 tok/s` | **PASS `517382` in `0.69s` (`24.2 t/s`, 93.0% hit)** | **2/2 PASS (`829417` @ 900k back + `517382` @ 500k back)** |

> **1M Context Memory Accounting on 16 GB RTX 5080 (`--kv k8v4 --kv-resident 16576 --kv-disk`):**
> - **Context KV VRAM:** **`0.46 GiB` (`470 MiB`)** — **47.4× smaller** than Stock FP16 (`21.78 GiB`, instant OOM on 16 GB and even 24 GB GPUs).
> - **Host KV Disk RAM:** **`33.0 MiB`** (`16.09 MiB` pinned staging + `1.00 MiB` pageable + `15.9 MiB` ring; **0 B** per-layer scale tables) + `1.27 GiB` pinned UVA `idx_pooled` host indexer.
> - **NVMe `O_DIRECT` Backing File:** `9.53 GiB` committed for `999,443` tokens (auto-unlinked delete-on-close).
> - **Hot MoE Experts in VRAM:** **`6,998` slots (`11.53 GiB`, `68%`)** — still higher than stock `int8 --kv-disk` at 262k (`6,880` slots, `67%`)!
> - Raw 512k & 1M JSON: [`benchmarks/basalt_v011_512k_1m_rtx5080.json`](../benchmarks/basalt_v011_512k_1m_rtx5080.json)

> **Why `16,576` cells for `--kv-disk`:** Unlike RAM streaming, `disk_prepare_part` treats any CLOCK eviction overflow inside an 8-row speculative verify window as fatal (`doorbell->failed = 1`). Multi-turn `156.7k` testing confirmed `8,192` cells overflows on Turn 2 (even on stock `int8`), whereas `16,576` cells (`4,144` slots = worst-case `8 × 514` blocks + `32` pinned SGF anchor blocks) is mathematically overflow-proof across all multi-turn contexts.

---

## What Changed in `spixe22/basalt`

1. **SGF Anchor Pinning in CLOCK Eviction (`src/models/qwen4exp/kernels/kv_stream.cu`):** pins the first 32 KV blocks (`128` attention-sink / system-prompt tokens) in VRAM whenever `n_slots > 64`.
2. **Row-Aware SGF-Compact Resident Floor (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_COMPACT=1`):** lowers streaming floor to `4,096` cells (single-token decode, `rows <= 1`), `8,192` cells (RAM speculative verify), or `16,576` cells (overflow-proof `--kv-disk` speculative verify).
3. **UVA Host-Mapped QSA Pooled Indexer (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_HOST_INDEXER=1`):** moves the `352 MiB` (`1.41 GiB` @ 1M) FP32 `idx_pooled` table into pinned device-mapped host memory, freeing `+212` extra MoE expert slots on RTX 5080.
4. **Streaming `--kv-resident` for Hybrid `k8v4` (`kv_stream.{hpp,cu}`, `layer.{hpp,cpp}`, `layer_run.cpp`, `record_qsa.cpp`, `prefill/{layout,qsa}.cpp`, `options.cpp`):** adds `kKvK8V4` 3-plane streaming runs (`k_q`, `k_scale`, `v_q4`), UVA host mirrors, and sparse prefill staging.
5. **Self-Contained `O_DIRECT` `--kv-disk` for `k8v4` & `k8v5` (`kv_disk.{hpp,cpp}`, `kv_stream.cu`, `kv_q4.cu`, `kv_k8v5.{hpp,cu}`, `decode/{layer,session,layer_run,verify/record_qsa}.cpp`, `prefill/qsa.cpp`, `load/{memory_plan,sessions}.cpp`, `cli/options.cpp`):** packs `k8v4` (`3,264 B`: `k_q + v_q4 + k_scale`) and `k8v5` (`3,712 B`: `k_q80 + v_q51`) completely inside single 4 KiB `O_DIRECT` NVMe pages with **0 B** per-layer scale tables and circular host-ring wrapping (`ring_blocks`) in both `kv_q4.cu` and `kv_k8v5.cu`.

### How to Run (Best 262k -> 1M Recipes on 16 GB RTX 5080)

```bash
# 1. Best all-round multi-turn 262k+ (K8V5 Disk: FP16 parity, 285 MiB KV VRAM, 35 MiB host RAM)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv k8v5 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 262144 --kv-pool 262144

# 2. Smallest VRAM + RAM disk footprint & fastest ultra-long decode (K8V4 Disk: 267 MiB KV VRAM, 33 MiB RAM)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv k8v4 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 262144 --kv-pool 262144

# 3. 1,000,000-Token Context on a Single 16 GB RTX 5080 (NVMe O_DIRECT: 0.46 GiB KV VRAM, 33 MiB Disk RAM, 6,998 VRAM experts)
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv k8v4 --kv-resident 16576 --kv-disk /path/on/nvme/kv_disk \
  --max-context 1048576 --kv-pool 1048576 \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144
```
