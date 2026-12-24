# Basalt v0.11.0 + TurboLab SGF-Compact (`Qwen4-35B-A3B-NVFP4`)

On [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, synced to `jesdga95/basalt` `v0.11.0`), we measured a 5-mode stock baseline and then ported TurboLab's **SGF-Compact Resident Pool + SGF Anchor Pinning (first 32 blocks / 128 sink tokens pinned in CLOCK) + UVA Host Indexer** on **NVIDIA GeForce RTX 5080 (16 GB, compute 12.0)** at **`262,144` context** (`--mmap-experts`, `--expert-profile data/profiles/qwen4exp-40x256.prof`, DFlash2 ON, `reasoning_effort="none"`, `temperature=0.0`).

![Basalt v0.11.0 + SGF-Compact on RTX 5080](../assets/basalt-v011-baseline-rtx5080.png)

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
| Stock `--kv nvfp4 --kv-resident 20480` | `0.56 GiB` | `6,937` (`11.43 GiB`) | `68%` | `19/25 (76.0%)` | `9/25 (36.0%)` | `768.6 tok/s` (`+61.8%`) | **`391.3 tok/s`** (`+74.3%`) |
| Stock `--kv int8 --kv-resident 20480 --kv-disk` | `0.65 GiB` | `6,880` (`11.34 GiB`) | `67%` | **22/25 (88.0%)** | `10/25 (40.0%)` | `763.3 tok/s` (`+60.7%`) | `373.4 tok/s` (`+66.4%`) |
| **TurboLab SGF-Compact 8k + Anchor + HostIdx + Disk** | **`0.22 GiB`** (`231 MB`) | **`7,146`** (`11.78 GiB`) | **`70%`** | **`21/25 (84.0%)`** | **`11/25 (44.0%)`** | **`781.1 tok/s` (`+64.4%`)** | `351.6 tok/s` (`+56.7%`) |

---

## Verified Long-Context Needle-in-a-Haystack (Disk Rehydration + DFlash2)

| Context Length | Mode (`BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1`) | Prefill Speed | Decode Speed | Expert Hit Rate | Exact Passkey Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`55,885` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | **`12,421 tok/s`** (`4.5s`) | — | — | **PASS (`914728`)** |
| **`130,585` tokens** | `--kv int8 --kv-resident 8192 --kv-disk` | **`9,104 tok/s`** (`14.3s`) | **`106.4 tok/s`** (`acc=80%`) | **`89.0%` (`0%` PCIe)** | **PASS (`682419`)** |
| `55,885` tokens | `--kv-resident 4096` with DFlash2 `spec=8` | `12,421 tok/s` | overflow (`HTTP 503`) | — | *Unsafe with `spec=8`; auto-clamped to `8192` when `rows > 1`* |

---

## What Changed in `spixe22/basalt`

1. **SGF Anchor Pinning in CLOCK Eviction (`src/models/qwen4exp/kernels/kv_stream.cu`):** pins the first 32 KV blocks (`128` attention-sink / system-prompt tokens) in VRAM whenever `n_slots > 64`, preventing sink thrashing on long contexts.
2. **Row-Aware SGF-Compact Resident Floor (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_COMPACT=1`):** lowers the streaming floor from `20,480` cells to `4,096` cells (single-token decode, `rows <= 1`) or `8,192` cells (speculative DFlash2/MTP verify, `rows > 1`).
3. **UVA Host-Mapped QSA Pooled Indexer (`src/models/qwen4exp/decode/layer.cpp`, `BASALT_SGF_HOST_INDEXER=1`):** moves the `352 MiB` (`1.41 GiB` @ 1M) FP32 `idx_pooled` table into pinned device-mapped host memory, freeing `+212` extra MoE expert slots on RTX 5080 with zero kernel regressions.

### How to Run (Best 262k Recipe on 16 GB RTX 5080)

```bash
BASALT_SGF_COMPACT=1 BASALT_SGF_HOST_INDEXER=1 ./bin/basalt serve \
  /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile data/profiles/qwen4exp-40x256.prof \
  --mmap-experts \
  --kv int8 --kv-resident 8192 --kv-disk /tmp/basalt_kv_disk \
  --max-context 262144 --kv-pool 262144
```
