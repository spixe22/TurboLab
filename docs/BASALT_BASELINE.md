# Basalt v0.11.0 Real-World Baseline (`Qwen4-35B-A3B-NVFP4`)

Before porting TurboLab's **SGF O(1)** and **D-LSA** extensions onto [`spixe22/basalt`](https://github.com/spixe22/basalt) (`feat/turbolab-kv-sparse-sgf`, synced to `jesdga95/basalt` `v0.11.0`, commit `2b7f58cd79`), we measured a 5-mode real-world coding baseline on **NVIDIA GeForce RTX 5080 (16 GB, compute 12.0)** at **`262,144` context** (`--mmap-experts`, `--expert-profile data/profiles/qwen4exp-40x256.prof`, DFlash2 enabled, `reasoning_effort="none"`, `temperature=0.0`).

![Basalt v0.11.0 Baseline on RTX 5080](../assets/basalt-v011-baseline-rtx5080.png)

---

## Measured Results (250 Execution-Verified Completions)

- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, 40 layers: 30 Gated DeltaNet + 10 QSA sparse attention, 256 routed experts/layer top-8)
- **Raw JSON:** [`benchmarks/basalt_v011_rtx5080_qwen4_35b.json`](../benchmarks/basalt_v011_rtx5080_qwen4_35b.json)
- **Evaluator:** [`benchmarks/run_basalt_eval.py`](../benchmarks/run_basalt_eval.py)

| Basalt v0.11.0 KV Mode (`262k`) | Context KV VRAM | Expert Slots in VRAM | Experts % VRAM | HumanEval Pass@1 | CRUXEval-O Pass@1 | Decode (HumanEval) | Decode (CRUXEval-O) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--kv fp16`** (Baseline) | `5.44 GiB` | `3,975` (`6.55 GiB`) | `39%` | **22/25 (88.0%)** | **10/25 (40.0%)** | `475.1 tok/s` | `224.4 tok/s` |
| **`--kv int8`** | `3.17 GiB` | `5,444` (`9.00 GiB`) | `53%` | `20/25 (80.0%)` | **`12/25 (48.0%)`** | `650.0 tok/s` (`+36.8%`) | `313.4 tok/s` (`+39.6%`) |
| **`--kv nvfp4`** *(Hadamard K)* | `1.85 GiB` | `6,155` (`10.14 GiB`) | `60%` | `18/25 (72.0%)` | `9/25 (36.0%)` | `717.0 tok/s` (`+50.9%`) | `324.9 tok/s` (`+44.8%`) |
| **`--kv nvfp4 --kv-resident 20480`** | **`0.56 GiB`** | **`6,937`** (`11.43 GiB`) | **`68%`** | `19/25 (76.0%)` | `9/25 (36.0%)` | **`768.6 tok/s`** (`+61.8%`) | **`391.3 tok/s`** (`+74.3%`) |
| **`--kv int8 --kv-resident 20480 --kv-disk`** | **`0.65 GiB`** | **`6,880`** (`11.34 GiB`) | **`67%`** | **22/25 (88.0%)** | **10/25 (40.0%)** | **`763.3 tok/s`** (`+60.7%`) | **`373.4 tok/s`** (`+66.4%`) |

---

## Key Takeaways Guiding Our Basalt Port

1. **Freeing KV VRAM directly accelerates MoE decoding (`+61%` to `+74%`):**
   Every GiB saved from KV cache automatically funds `~600` additional hot MoE experts in RTX 5080 VRAM, slashing CPU/SSD expert misses. Moving from `fp16` (`3,975` experts) to `int8 --kv-resident 20480 --kv-disk` (`6,880` experts) boosted HumanEval throughput from `475.1` to **`763.3 tok/s`** (`+60.7%`).
2. **`--kv nvfp4` loses coding accuracy on Qwen4-35B-A3B (`88% -> 72–76%` HumanEval):**
   By contrast, **`--kv int8 --kv-resident 20480 --kv-disk`** preserves **100% of FP16 accuracy** (`22/25` HumanEval, `10/25` CRUXEval-O) at virtually the same peak speed (`763.3` vs `768.6 tok/s`) with **zero full-KV RAM footprint**.
3. **Target for TurboLab's Basalt upgrades:**
   - **SGF O(1) compact resident floor (< 20,480 cells) for `int8 --kv-disk`:** freeing the remaining `~550 MiB` of resident KV pushes VRAM experts past **`~7,210` slots (`70.4%`)** without `nvfp4` quality loss.
   - **Hybrid `k8v4` / `k8v5` with `--kv-resident` + `--kv-disk`:** keeps exact `INT8` keys (`88%` accuracy) while shrinking disk I/O and host ring memory.
