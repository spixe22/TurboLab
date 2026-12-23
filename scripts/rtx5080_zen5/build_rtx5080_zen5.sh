#!/usr/bin/env bash
set -euo pipefail

# Build BeeLlama v0.5.0 + Query-Aware D-LSA for NVIDIA RTX 5080 (Blackwell sm_120a) + AMD Ryzen 7 9800X3D (Zen 5 AVX-512)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-${SCRIPT_DIR}/../../llama.cpp}"
PRESET="${PRESET:-x64-linux-rtx5080-zen5-release}"
BUILD_DIR="${LLAMA_DIR}/build-${PRESET}"
JOBS="${JOBS:-16}"

# Ensure Arch/Manjaro CUDA toolkit is in PATH and compatible host compiler is selected
if [[ -d /opt/cuda/bin ]]; then
    export PATH="/opt/cuda/bin:${PATH}"
    export CUDACXX="/opt/cuda/bin/nvcc"
fi
if [[ -z "${CUDAHOSTCXX:-}" ]]; then
    if [[ -x /opt/cuda/bin/g++ ]]; then
        export CUDAHOSTCXX="/opt/cuda/bin/g++"
    elif command -v g++-15 >/dev/null 2>&1; then
        export CUDAHOSTCXX="$(command -v g++-15)"
    elif command -v g++-14 >/dev/null 2>&1; then
        export CUDAHOSTCXX="$(command -v g++-14)"
    fi
fi

echo "[build] nvcc: $(which nvcc) | CUDAHOSTCXX=${CUDAHOSTCXX:-default}"
echo "[build] Configuring preset '${PRESET}' in ${LLAMA_DIR}..."
cmake -S "${LLAMA_DIR}" --preset "${PRESET}"

echo "[build] Compiling llama-server, llama-cli, llama-bench, llama-lsa-eval, test-lsa (-j${JOBS})..."
cmake --build "${BUILD_DIR}" \
    --target llama-server llama-cli llama-bench llama-lsa-eval test-lsa \
    -j "${JOBS}"

echo "[build] Verifying D-LSA unit tests..."
if [[ -f "${SCRIPT_DIR}/../../models/qwen_lsa.gguf" ]]; then
    "${BUILD_DIR}/bin/test-lsa" "${SCRIPT_DIR}/../../models/qwen_lsa.gguf"
else
    "${BUILD_DIR}/bin/test-lsa"
fi

echo "[build] Done. Binaries are in ${BUILD_DIR}/bin"
