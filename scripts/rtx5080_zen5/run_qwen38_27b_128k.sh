#!/usr/bin/env bash
set -euo pipefail

# Production profile 1: Qwen3.8-27B-UD-Q4_K_M (48 DeltaNet + 16 Full-Attn) @ 128k context
# Hardware: NVIDIA RTX 5080 (16 GB GDDR7) + AMD Ryzen 7 9800X3D (8C/16T Zen 5, 96 MB 3D V-Cache) + 64 GB DDR5-6000
# Host: 192.0.2.10
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_BIN="${BUILD_BIN:-${REPO_ROOT}/llama.cpp/build-x64-linux-rtx5080-zen5-release/bin/llama-server}"

MODEL="${MODEL:-${REPO_ROOT}/models/Qwen3.8-27B-UD-Q4_K_M.gguf}"
SIDECAR="${SIDECAR:-${REPO_ROOT}/models/qwen_lsa.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

# KV cache quantization: q3_0/q3_0 (default balanced, ~2.88 GB @ 128k) or q3_0/q2_0 (max speed + Attention Denoising)
CTK="${CTK:-q3_0}"
CTV="${CTV:-q3_0}"
LSA_TOP_K="${LSA_TOP_K:-2048}"
CTX_SIZE="${CTX_SIZE:-131072}"

# Optional EMA smoothing for query vector (1.0 = exact last query, 0.75 = smoothed)
export LLAMA_LSA_Q_EMA="${LLAMA_LSA_Q_EMA:-1.0}"
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# Thread policy for Ryzen 9800X3D (single 8-core CCD with 96 MB 3D V-Cache):
# -t 8   : 1 thread per physical core during decode -> avoids SMT L3 thrashing so 67 MB D-LSA centroids stay in 3D V-Cache
# -tb 16 : all 16 hardware threads during batch prefill
exec "${BUILD_BIN}" \
    -m "${MODEL}" \
    --lsa-projections "${SIDECAR}" \
    --lsa-top-k "${LSA_TOP_K}" \
    -c "${CTX_SIZE}" \
    -fit on \
    -fa on \
    -ctk "${CTK}" \
    -ctv "${CTV}" \
    --cache-prompt \
    -np 1 \
    -t 8 \
    -tb 16 \
    -b 2048 \
    -ub 512 \
    --host "${HOST}" \
    --port "${PORT}"
