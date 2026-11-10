#!/bin/bash
set -u
M=./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf
T=$1; N=32768; OUT=results/stage0
BIN=./llama.cpp/build/bin/llama-lsa-eval
COMMON="-m $M --text $T --n-ctx $N --n-nat 256 --copy-src 3000 --copy-len 256"
export LLAMA_LOOP_LAYERS=off
# control 1: vanilla vs vanilla (noise floor)
$BIN $COMMON --ref $OUT/ref_$N.bin --out $OUT/ctrl_vanilla_$N.json
# control 2: LSA selecting ALL buckets (should equal dense)
LLAMA_LSA_TOP_P=4096 $BIN $COMMON --sidecar models/qwen35moe_lsa.gguf --lsa-top-k 40000 --ref $OUT/ref_$N.bin --out $OUT/ctrl_lsa_all_$N.json
