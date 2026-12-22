#!/usr/bin/env bash
set -euo pipefail

# Production profile 2: Hybrid CPU+GPU MoE (e.g. Qwen3.5-35B-A3B / GLM-4.7-Flash) @ 128k context
# Keeps Attention, Routers, Shared Experts, KV Cache, and D-LSA 100% in 16 GB GDDR7 (960 GB/s),
# while offloading sparse routed experts to 64 GB DDR5-6000 (~80 GB/s) executed by Ryzen 9800X3D Zen 5 AVX-512!
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_BIN="${BUILD_BIN:-${REPO_ROOT}/llama.cpp/build-x64-linux-rtx5080-zen5-release/bin/llama-server}"

MODEL="${MODEL:-${REPO_ROOT}/models/Qwen3.5-35B-A3B-Q4_K_M.gguf}"
SIDECAR="${SIDECAR:-${REPO_ROOT}/models/qwen35moe_lsa.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-131072}"
LSA_TOP_K="${LSA_TOP_K:-2048}"

# Offload routed experts to CPU DDR5-6000 while keeping shared experts + attention + KV cache on RTX 5080 GDDR7.
# Adjust regex or layer range (e.g., blk\.(1[0-9]|[2-9][0-9])\.ffn_.*_exps.=CPU) to fill spare VRAM with hot early-layer experts!
MOE_OFFLOAD_REGEX="${MOE_OFFLOAD_REGEX:-.ffn_(up|down|gate)_exps.=CPU}"

export OMP_PROC_BIND=true
export OMP_PLACES=cores

ARGS=(
    -m "${MODEL}"
    -ngl 99
    -ot "${MOE_OFFLOAD_REGEX}"
    -c "${CTX_SIZE}"
    -fa on
    -ctk q4_0
    -ctv q3_0
    --cache-prompt
    -np 1
    -t 8
    -tb 16
    -b 2048
    -ub 512
    --host "${HOST}"
    --port "${PORT}"
)

if [[ -f "${SIDECAR}" ]]; then
    ARGS+=(--lsa-projections "${SIDECAR}" --lsa-top-k "${LSA_TOP_K}")
fi

exec "${BUILD_BIN}" "${ARGS[@]}"
