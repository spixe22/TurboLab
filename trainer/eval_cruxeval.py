#!/usr/bin/env python3
"""
CRUXEval-O (Code Execution Reasoning) Benchmark Evaluator:
Evaluates mental code execution capability (input -> output trace)
comparing Vanilla Baseline vs 13-Layer Recurrent Middle Cascade (16..28).
Dataset: cruxeval-org/cruxeval (Meta, 2024 - completely unseen execution benchmark).
"""

import argparse
import ast
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datasets import load_dataset


def kill_port(port: int):
    try:
        out = subprocess.check_output(["lsof", "-t", f"-i:{port}"]).decode().strip()
        if out:
            for p in out.splitlines():
                try:
                    os.kill(int(p), signal.SIGKILL)
                except Exception:
                    pass
    except Exception:
        pass


def wait_healthy(port: int, timeout: int = 60) -> bool:
    start = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    d = json.loads(resp.read().decode())
                    if d.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_server(model_path: str, loop_spec: str, port: int = 8089, lora_path: str = "", prefill_only: bool = False, extra_env: dict = None) -> subprocess.Popen:
    kill_port(port)
    time.sleep(0.5)

    env = os.environ.copy()
    if loop_spec:
        env["LLAMA_LOOP_LAYERS"] = loop_spec
    else:
        env["LLAMA_LOOP_LAYERS"] = "off"

    if lora_path:
        env["LLAMA_LOOP_LORA"] = lora_path
    else:
        env.pop("LLAMA_LOOP_LORA", None)

    if prefill_only:
        env["LLAMA_LOOP_PREFILL_ONLY"] = "1"
    else:
        env.pop("LLAMA_LOOP_PREFILL_ONLY", None)

    if extra_env:
        env.update(extra_env)

    cmd = [
        "./llama.cpp/build/bin/llama-server",
        "-m", model_path,
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "-t", "8",
        "--port", str(port),
        "-np", "1",
        "--no-reasoning-preserve",
        "--no-cache-prompt",
    ]
    log_f = open(f"llama_server_cruxeval_{port}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    if not wait_healthy(port, timeout=60):
        proc.terminate()
        raise RuntimeError("llama-server failed to start healthy")
    return proc


def complete(port: int, code: str, inp: str, max_tokens: int = 128) -> str:
    url = f"http://127.0.0.1:{port}/completion"
    instruct_prompt = (
        f"[gMASK]<sop><|user|>\n"
        f"You are evaluating the execution of a Python function.\n"
        f"```python\n{code}\n```\n\n"
        f"What is the exact return value of `f({inp})`?\n"
        f"Output ONLY the raw return value as a Python literal (for example: 42, 'result', [1, 2], etc.), without markdown or explanation:\n"
        f"<|assistant|>\n"
    )
    payload = {
        "prompt": instruct_prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stop": ["<|user|>", "<|assistant|>", "<|endoftext|>"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode())
    raw = res.get("content", "").strip()
    if "```python" in raw:
        raw = raw.split("```python")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    return lines[0] if lines else ""


def check_match(pred_raw: str, expected_str: str) -> bool:
    pred = pred_raw.strip()
    expected = expected_str.strip()

    if pred == expected:
        return True

    # Strip markdown code formatting if any leaked
    if "```" in pred:
        parts = pred.split("```")
        if len(parts) >= 2:
            pred = parts[1].strip()
            if pred.startswith("python"):
                pred = pred[6:].strip()
        lines = [l.strip() for l in pred.splitlines() if l.strip()]
        if lines:
            pred = lines[0]

    if pred == expected:
        return True

    # Literal evaluation comparison
    try:
        val_pred = ast.literal_eval(pred)
        val_exp = ast.literal_eval(expected)
        if val_pred == val_exp:
            return True
    except Exception:
        pass

    # Handle string literal quotes
    if repr(expected) == pred or repr(pred) == expected:
        return True

    try:
        val_exp = ast.literal_eval(expected)
        if repr(val_exp) == pred or str(val_exp) == pred:
            return True
    except Exception:
        pass

    return False


def evaluate_cruxeval_tasks(port: int, tasks: list, mode_name: str, max_tokens: int = 128) -> dict:
    passed = 0
    results = []

    print(f"\n=======================================================")
    print(f"   Evaluating CRUXEval-O: {mode_name} ({len(tasks)} tasks)")
    print(f"=======================================================")

    for i, t in enumerate(tasks):
        task_id = t["id"]
        code = t["code"]
        inp = t["input"]
        exp = t["output"]

        t0 = time.time()
        pred = complete(port, code, inp, max_tokens=max_tokens)
        dt = time.time() - t0

        ok = check_match(pred, exp)
        if ok:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"[{mode_name}] Task {i+1:2d}/{len(tasks)}: {task_id:12s} -> {status} (exp: {exp[:25]}, pred: {pred[:25]}) ({dt:.2f}s)")
        results.append({
            "task_id": task_id,
            "status": status,
            "expected": exp,
            "prediction": pred,
            "time_sec": round(dt, 2),
        })

    pass_rate = (passed / len(tasks)) * 100.0 if tasks else 0.0
    print(f"\n[summary] {mode_name}: {passed}/{len(tasks)} Passed ({pass_rate:.1f}%)\n")
    return {
        "mode": mode_name,
        "total": len(tasks),
        "passed": passed,
        "pass_rate_pct": pass_rate,
        "results": results
    }


def main():
    parser = argparse.ArgumentParser(description="CRUXEval-O Evaluator")
    parser.add_argument("--model-path", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--loop-spec", type=str, default="")
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--skip-vanilla", action="store_true")
    parser.add_argument("--cached-vanilla", type=str, default="")
    parser.add_argument("--extra-env", action="append", default=[], help="Extra env KEY=VALUE pairs for recurrent server")
    parser.add_argument("--n-tasks", type=int, default=50)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--out", type=str, default="results/stage0/cruxeval_results.json")
    args = parser.parse_args()

    extra_env = {}
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v

    ds = load_dataset("cruxeval-org/cruxeval", split="test")
    tasks = [ds[i] for i in range(min(args.n_tasks, len(ds)))]

    all_res = {}

    # 1. Run Vanilla Baseline
    if args.skip_vanilla and args.cached_vanilla and os.path.exists(args.cached_vanilla):
        with open(args.cached_vanilla) as f:
            all_res["vanilla"] = json.load(f)["vanilla"]
            print(f"[vanilla] Reusing {len(all_res['vanilla']['results'])} cached vanilla tasks (Pass@1: {all_res['vanilla']['pass_rate_pct']:.1f}%)")
    else:
        print("\n>>> STAGE 1: Testing Vanilla Baseline (r=0)...")
        srv_vanilla = start_server(args.model_path, loop_spec="off", port=args.port, lora_path="")
        try:
            all_res["vanilla"] = evaluate_cruxeval_tasks(args.port, tasks, "Vanilla Baseline")
        finally:
            srv_vanilla.terminate()
            srv_vanilla.wait()
            kill_port(args.port)
            time.sleep(1)

    # 2. Run Recurrent Model
    mode_label = f"Recurrent [{args.loop_spec}]" + (f" + LoRA ({os.path.basename(args.lora_path)})" if args.lora_path else "")
    if extra_env:
        mode_label += f" {extra_env}"
    print(f"\n>>> STAGE 2: Testing {mode_label}...")
    srv_rec = start_server(args.model_path, loop_spec=args.loop_spec, port=args.port, lora_path=args.lora_path, prefill_only=args.prefill_only, extra_env=extra_env)
    try:
        all_res["recurrent"] = evaluate_cruxeval_tasks(args.port, tasks, mode_label)
    finally:
        srv_rec.terminate()
        srv_rec.wait()
        kill_port(args.port)

    # Comparison diff
    v_results = {r["task_id"]: r["status"] for r in all_res["vanilla"]["results"]}
    r_results = {r["task_id"]: r["status"] for r in all_res["recurrent"]["results"]}
    gained = [t for t in v_results if v_results[t] == "FAIL" and r_results.get(t) == "PASS"]
    lost   = [t for t in v_results if v_results[t] == "PASS" and r_results.get(t) == "FAIL"]

    all_res["comparison"] = {
        "gained_tasks": gained,
        "lost_tasks": lost,
        "net_gain": len(gained) - len(lost),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_res, f, indent=2)

    print(f"\n=======================================================")
    print(f"   CRUXEVAL-O BENCHMARK SUMMARY")
    print(f"=======================================================")
    print(f" Vanilla Pass@1  : {all_res['vanilla']['passed']}/{all_res['vanilla']['total']} ({all_res['vanilla']['pass_rate_pct']:.1f}%)")
    print(f" Recurrent Pass@1: {all_res['recurrent']['passed']}/{all_res['recurrent']['total']} ({all_res['recurrent']['pass_rate_pct']:.1f}%)")
    print(f" Gained (FAIL -> PASS): {gained} (+{len(gained)})")
    print(f" Lost   (PASS -> FAIL): {lost} (-{len(lost)})")
    print(f" Net Gain             : {len(gained) - len(lost)}")
    print(f" Results saved to: {args.out}\n")


if __name__ == "__main__":
    main()
