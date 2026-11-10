#!/bin/bash
# Stage 0: decode-phase fidelity of D-LSA vs vanilla (teacher-forced), optional loop configs.
set -u
M=./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf
T=$1; N=${2:-32768}; OUT=results/stage0
BIN=./llama.cpp/build/bin/llama-lsa-eval
COMMON="-m $M --text $T --n-ctx $N --n-nat 256 --copy-src 3000 --copy-len 256"
export LLAMA_LOOP_LAYERS=off
$BIN $COMMON --save-ref $OUT/ref_$N.bin --out $OUT/vanilla_$N.json
for K in 2048 4096; do
  $BIN $COMMON --sidecar models/qwen35moe_lsa.gguf --lsa-top-k $K --ref $OUT/ref_$N.bin --out $OUT/lsa_k${K}_$N.json
done
