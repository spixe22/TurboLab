#!/bin/bash
set -e
M="./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf"
T="plans/scratch/swe_text.txt"
N=32768
OUT="results/stage0"
export LLAMA_LOOP_LAYERS=off
export LLAMA_LSA_TOP_P=4096
./llama.cpp/build/bin/llama-lsa-eval \
    -m "$M" \
    --text "$T" \
    --n-ctx "$N" \
    --n-nat 256 \
    --copy-src 3000 \
    --copy-len 256 \
    --sidecar models/qwen35moe_lsa.gguf \
    --lsa-top-k 40000 \
    --ref "$OUT/ref_$N.bin" \
    --out "$OUT/ctrl_lsa_all_fixed_$N.json"
