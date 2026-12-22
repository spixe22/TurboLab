#!/usr/bin/env bash
set -euo pipefail

# End-to-end validation & benchmark suite for RTX 5080 (192.0.2.10) + Ryzen 9800X3D
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/llama.cpp/build-x64-linux-rtx5080-zen5-release}"

MODEL="${MODEL:-${REPO_ROOT}/models/Qwen3.8-27B-UD-Q4_K_M.gguf}"
SIDECAR="${SIDECAR:-${REPO_ROOT}/models/qwen_lsa.gguf}"
TEXT="${TEXT:-${REPO_ROOT}/llama.cpp/src/llama-context.cpp}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/rtx5080_zen5}"
mkdir -p "${OUT_DIR}"

echo "=== [1/3] Unit Tests (test-lsa) ==="
"${BUILD_DIR}/bin/test-lsa" "${SIDECAR}" | tee "${OUT_DIR}/test_lsa.log"

echo "=== [2/3] Retrieval Fidelity (llama-lsa-eval: Dense vs StreamingLLM vs Query-Aware D-LSA) ==="
"${BUILD_DIR}/bin/llama-lsa-eval" \
    -m "${MODEL}" --text "${TEXT}" \
    --n-ctx 8192 --n-nat 64 --copy-src 500 --copy-len 96 \
    --save-ref "${OUT_DIR}/ref_8k.bin" --out "${OUT_DIR}/eval_dense_8k.json" -ngl 99

LLAMA_LSA_NO_QUERY=1 LLAMA_LSA_DISABLE_CLUSTER=1 "${BUILD_DIR}/bin/llama-lsa-eval" \
    -m "${MODEL}" --text "${TEXT}" --sidecar "${SIDECAR}" --lsa-top-k 512 \
    --n-ctx 8192 --n-nat 64 --copy-src 500 --copy-len 96 \
    --ref "${OUT_DIR}/ref_8k.bin" --out "${OUT_DIR}/eval_streamingllm_8k.json" -ngl 99

"${BUILD_DIR}/bin/llama-lsa-eval" \
    -m "${MODEL}" --text "${TEXT}" --sidecar "${SIDECAR}" --lsa-top-k 512 \
    --n-ctx 8192 --n-nat 64 --copy-src 500 --copy-len 96 \
    --ref "${OUT_DIR}/ref_8k.bin" --out "${OUT_DIR}/eval_dlsa_query_aware_8k.json" -ngl 99

echo "=== [3/3] Throughput Matrix (llama-bench) ==="
"${BUILD_DIR}/bin/llama-bench" \
    -m "${MODEL}" -fa 1 -t 8 -p 2048,8192 -n 128 -r 3 -o json \
    > "${OUT_DIR}/llama_bench_rtx5080.json"

echo "=== Benchmark suite complete. Results in ${OUT_DIR} ==="
