#!/usr/bin/env bash
set -euo pipefail

# Sync lsa-complext (code + scripts + sidecars) to RTX 5080 + Ryzen 9800X3D workstation (192.0.2.10)
# Resilient to intermittent Wi-Fi drops: uses rsync --partial with retries and detached nohup remote build.
TARGET_HOST="${TARGET_HOST:-192.0.2.10}"
TARGET_USER="${TARGET_USER:-user}"
SSH_PORT="${SSH_PORT:-22}"
REMOTE_DIR="${REMOTE_DIR:-~/lsa-complext}"
SSH_OPTS="-p ${SSH_PORT} -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[deploy] Waiting for SSH on ${TARGET_USER}@${TARGET_HOST}:${SSH_PORT}..."
for i in $(seq 1 10); do
    if ssh ${SSH_OPTS} "${TARGET_USER}@${TARGET_HOST}" "uname -a && nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader"; then
        break
    fi
    echo "[deploy] Retry $i/10 in 3s..."
    sleep 3
done

echo "[deploy] Syncing source tree (resumable --partial with retries)..."
for i in $(seq 1 5); do
    if rsync -avz --partial --timeout=20 \
        -e "ssh ${SSH_OPTS}" \
        --exclude '.git/' \
        --exclude '.codegraph/' \
        --exclude 'llama.cpp/build/' \
        --exclude 'llama.cpp/build-*/' \
        --include '/models/*_lsa.gguf' \
        --exclude '/models/*.gguf' \
        --exclude '/data/' \
        --exclude '/results/' \
        --exclude '*.log' \
        "${REPO_ROOT}/" "${TARGET_USER}@${TARGET_HOST}:${REMOTE_DIR}/"; then
        break
    fi
    echo "[deploy] rsync interrupted, retrying ($i/5) in 3s..."
    sleep 3
done

echo "[deploy] Launching detached remote build (survives Wi-Fi drops) -> ~/lsa_build.log ..."
ssh ${SSH_OPTS} "${TARGET_USER}@${TARGET_HOST}" \
    "cd ${REMOTE_DIR} && nohup bash scripts/rtx5080_zen5/build_rtx5080_zen5.sh > ~/lsa_build.log 2>&1 </dev/null & echo BUILD_PID=\$!"

echo "[deploy] Build started in background on ${TARGET_HOST}. Check progress anytime with:"
echo "  ssh ${SSH_OPTS} ${TARGET_USER}@${TARGET_HOST} 'tail -n 40 ~/lsa_build.log'"
