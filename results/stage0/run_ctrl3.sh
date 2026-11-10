#!/bin/bash
M=./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf
T=plans/scratch/swe_text.txt
N=32768; OUT=results/stage0
COMMON="-m $M --text $T --n-ctx $N --n-nat 256 --copy-src 3000 --copy-len 256"
export LLAMA_LOOP_LAYERS=off
LLAMA_LSA_FORCE_IDENTITY=1 ./llama.cpp/build/bin/llama-lsa-eval $COMMON --sidecar models/qwen35moe_lsa.gguf --lsa-top-k 40000 --ref $OUT/ref_$N.bin --out $OUT/ctrl_lsa_identity_$N.json 2>/dev/null
