#!/usr/bin/env python3
"""
Automated Layer-by-Layer Fixed-Point Surgery & Joint Audit Pipeline for Qwen3.6-35B-A3B.
Iterates over candidate layers, extracts activations under recurrence,
optimizes shared expert and router weights directly in GGUF,
evaluates per-layer stability and multi-layer joint convergence.
"""

import argparse
import json
import os
import subprocess
import sys


def run_cmd(cmd: str, env: dict = None, desc: str = ""):
    print(f"\n[pipeline] >>> {desc}\n[cmd] {cmd}")
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    res = subprocess.run(cmd, shell=True, env=full_env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[pipeline] ERROR: Command failed with code {res.returncode}")
        print(f"[pipeline] STDERR:\n{res.stderr}")
        raise RuntimeError(f"Command failed: {cmd}")
    return res.stdout, res.stderr


def main():
    parser = argparse.ArgumentParser(description="Automated Recurrence Surgery Pipeline")
    parser.add_argument("--base-model", type=str, required=True, help="Path to base vanilla GGUF")
    parser.add_argument("--recurrent-model", type=str, required=True, help="Path to recurrent clone GGUF")
    parser.add_argument("--text", type=str, default="prompt_long.txt", help="Prompt text file")
    parser.add_argument("--layers", type=str, default="4,5,8", help="Comma-separated list of layers to process")
    parser.add_argument("--loops", type=int, default=1, help="Recurrence loop count")
    parser.add_argument("--alpha", type=float, default=0.15, help="Recurrence residual alpha")
    parser.add_argument("--steps", type=int, default=250, help="Training steps per layer")
    parser.add_argument("--damping", type=float, default=0.20, help="Target contraction ratio for f1")
    parser.add_argument("--train-router", action="store_true", help="Include router gate in surgery")
    parser.add_argument("--out-dir", type=str, default="results/stage0", help="Directory for artifacts")
    parser.add_argument("--config-out", type=str, default="config/fixed_point_recurrence_35b.json", help="Final loop recipe JSON")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.config_out), exist_ok=True)

    layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    print(f"[pipeline] Initializing pipeline for layers: {layer_list}")
    print(f"[pipeline] Base Model: {args.base_model}")
    print(f"[pipeline] Recurrent Model: {args.recurrent_model}")

    dump_bin = "./llama.cpp/build/bin/llama-dump-layer-acts"
    audit_bin = "./llama.cpp/build/bin/llama-recurrence-audit"
    python_bin = sys.executable

    per_layer_results = {}

    for l in layer_list:
        print(f"\n=======================================================")
        print(f"   STAGE: Fixed-Point Surgery for Layer {l}")
        print(f"=======================================================")

        acts_file = os.path.join(args.out_dir, f"acts_loop_layer{l}.bin")

        # Step 1: Dump activations under 1-step recurrence
        if not os.path.exists(acts_file):
            print(f"[pipeline] Dumping activations for Layer {l}...")
            dump_cmd = (
                f"{dump_bin} -m '{args.base_model}' --text '{args.text}' "
                f"--layer {l} --n-tokens 256 --out '{args.out_dir}/acts_loop_layer'"
            )
            run_cmd(dump_cmd, env={"LLAMA_LOOP_LAYERS": f"{l}:{args.loops}:{args.alpha}"}, desc=f"Extract Layer {l} Acts")
        else:
            print(f"[pipeline] Reusing existing activations: {acts_file}")

        # Step 2: Weight surgery
        print(f"[pipeline] Training Layer {l} Fixed-Point Weight Surgery...")
        train_cmd = (
            f"PYTHONPATH=llama.cpp/gguf-py {python_bin} trainer/train_layer_recurrence.py "
            f"--model '{args.base_model}' --out-model '{args.recurrent_model}' "
            f"--acts '{acts_file}' --layer {l} --steps {args.steps} --damping {args.damping}"
        )
        if args.train_router:
            train_cmd += " --train-router"
        run_cmd(train_cmd, desc=f"Optimize Layer {l} Weights")

        # Step 3: Layerwise audit
        print(f"[pipeline] Auditing Layer {l} stability on recurrent model...")
        audit_cmd = (
            f"{audit_bin} -m '{args.recurrent_model}' --text '{args.text}' "
            f"--n-prefill 512 --n-decode 64 --loops {args.loops} --alpha {args.alpha} "
            f"--layer-start {l} --layer-end {l} --out '{args.out_dir}/audit_layer{l}.json'"
        )
        stdout, _ = run_cmd(audit_cmd, desc=f"Audit Layer {l}")
        print(stdout)

        # Parse result
        audit_res_path = f"{args.out_dir}/audit_layer{l}.json"
        if os.path.exists(audit_res_path):
            with open(audit_res_path) as f:
                d = json.load(f)
                if d.get("layers"):
                    per_layer_results[l] = d["layers"][0]

    # Step 4: Joint Recurrence Evaluation
    print(f"\n=======================================================")
    print(f"   STAGE: Joint Multi-Layer Recurrence Evaluation")
    print(f"=======================================================")

    # Select stable/improving layers
    all_evaluated = [7, 10, 36] + layer_list
    unique_layers = sorted(list(set(all_evaluated)))
    joint_spec_items = []
    for l in unique_layers:
        a = 0.05 if l >= 32 else 0.15
        joint_spec_items.append(f"{l}:{args.loops}:{a:.2f}")

    joint_spec = ",".join(joint_spec_items)
    print(f"[pipeline] Evaluating Joint Multi-Layer Recurrence: [{joint_spec}]")

    joint_cmd = (
        f"{audit_bin} -m '{args.recurrent_model}' --text '{args.text}' "
        f"--n-prefill 512 --n-decode 64 --custom-loops '{joint_spec}' "
        f"--out '{args.out_dir}/joint_audit.json'"
    )
    stdout, _ = run_cmd(joint_cmd, desc="Joint Multi-Layer Audit")
    print(stdout)

    # Save final config recipe
    recipe_data = {
        "model": args.recurrent_model,
        "active_layers": unique_layers,
        "joint_spec": joint_spec,
        "per_layer_metrics": per_layer_results
    }
    with open(args.config_out, "w") as f:
        json.dump(recipe_data, f, indent=2)

    print(f"[pipeline] Successfully generated loop configuration at {args.config_out}")


if __name__ == "__main__":
    main()
