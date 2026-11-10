#!/usr/bin/env python3
"""
MBPP (Mostly Basic Python Problems) Pass@1 Evaluator.
Compares Vanilla Baseline vs Recurrent Model (with Prefill-Only & LoRA options)
on the MBPP Sanitized benchmark.
"""

import argparse
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import List, Dict, Any
from datasets import load_dataset


def kill_port(port: int):
    try:
        out = subprocess.check_output(["lsof", "-t", f"-i:{port}"]).decode().strip()
        if out:
            pids = [int(p) for p in out.splitlines()]
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except subprocess.CalledProcessError:
        pass


def wait_healthy(port: int, timeout: int = 60) -> bool:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def start_server(model_path: str, loop_spec: str, port: int = 8089, lora_path: str = "", prefill_only: bool = False) -> subprocess.Popen:
    kill_port(port)
    time.sleep(0.5)

    env = os.environ.copy()
    if loop_spec and loop_spec != "off":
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

    cmd = [
        "./llama.cpp/build/bin/llama-server",
        "-m", model_path,
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "-t", "8",
        "--port", str(port),
        "-np", "1",
        "--no-cache-prompt",
        "--slot-prompt-similarity", "0.0",
    ]

    log_path = f"llama_server_mbpp_{port}.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    if not wait_healthy(port, timeout=90):
        proc.terminate()
        kill_port(port)
        raise RuntimeError(f"Server failed to start on port {port}. See {log_path}")

    return proc


def complete(port: int, prompt: str, max_tokens: int = 384) -> str:
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stop": ["\n```", "\nassert ", "\nprint("],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return res.get("content", "")
    except Exception as e:
        print(f"Completion error: {e}")
        return ""


def clean_code(raw_completion: str) -> str:
    code = raw_completion
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[0]
    for stop_str in ["\n# Test", "\n# Example", "\n# The function", "\nprint(", "\nassert "]:
        if stop_str in code:
            code = code.split(stop_str)[0]
    return code.strip()


def run_code_with_timeout(code_str: str, timeout_sec: float = 3.0) -> bool:
    def target(conn):
        try:
            exec_globals = {}
            exec(code_str, exec_globals)
            conn.send(True)
        except Exception:
            conn.send(False)

    ctx = multiprocessing.get_context("fork")
    parent_conn, child_conn = ctx.Pipe()
    p = ctx.Process(target=target, args=(child_conn,))
    p.start()
    p.join(timeout=timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    if parent_conn.poll():
        return parent_conn.recv()
    return False


import re


def extract_func_name(test_list: List[str]) -> str:
    for t in test_list:
        m = re.search(r'assert\s+([a-zA-Z_0-9]+)\s*\(', t)
        if m:
            return m.group(1)
    return ""


def build_mbpp_prompt(task: Dict[str, Any]) -> tuple:
    """Format standard MBPP instruction prompt with tests and signature prefix."""
    description = task.get("prompt", "").strip()
    test_list = task.get("test_list", [])
    examples_str = "\n".join(test_list[:3])
    
    func_name = extract_func_name(test_list)
    if func_name:
        prefix = f"def {func_name}("
        prompt = f'"""\n{description}\nYour code should satisfy these tests:\n{examples_str}\n"""\n{prefix}'
        return prompt, prefix
    else:
        prompt = f'"""\n{description}\nYour code should satisfy these tests:\n{examples_str}\n"""\n```python\n'
        return prompt, ""


def evaluate_tasks(port: int, tasks: list, mode_name: str) -> dict:
    passed = 0
    results = []

    print(f"\n=======================================================")
    print(f"   Evaluating MBPP: {mode_name} ({len(tasks)} tasks)")
    print(f"=======================================================")

    for i, t in enumerate(tasks):
        task_id = t["task_id"]
        prompt, prefix = build_mbpp_prompt(t)
        test_imports = "\n".join(t.get("test_imports", []))
        tests = "\n".join(t.get("test_list", []))

        t0 = time.time()
        raw = complete(port, prompt)
        dt = time.time() - t0

        code_body = clean_code(raw)
        if prefix and not code_body.startswith("def "):
            code_body = prefix + code_body

        full_exec_code = f"{test_imports}\n{code_body}\n{tests}\n"

        ok = run_code_with_timeout(full_exec_code, timeout_sec=4.0)
        if ok:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"[{mode_name}] Task {i+1:3d}/{len(tasks)}: MBPP/{task_id:<4} -> {status} ({dt:.2f}s)")
        results.append({
            "task_id": task_id,
            "status": status,
            "time_sec": round(dt, 2),
            "completion": code_body
        })

    pass_rate = (passed / len(tasks)) * 100.0 if tasks else 0.0
    print(f"\n[{mode_name}] Result: {passed}/{len(tasks)} Passed ({pass_rate:.1f}%)\n")

    return {
        "mode": mode_name,
        "total": len(tasks),
        "passed": passed,
        "pass_rate_pct": round(pass_rate, 2),
        "results": results
    }


def main():
    parser = argparse.ArgumentParser(description="MBPP Pass@1 Evaluator")
    parser.add_argument("--vanilla-model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--recurrent-model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--loop-spec", type=str, default="16:1:0.08,24:1:0.08")
    parser.add_argument("--lora-path", type=str, default="results/stage0/lora_py_16_24_scale01.bin")
    parser.add_argument("--prefill-only", action="store_true", help="Enable prefill-only recurrence")
    parser.add_argument("--skip-vanilla", action="store_true", help="Skip vanilla baseline run if already evaluated")
    parser.add_argument("--cached-vanilla", type=str, default="", help="Path to json file containing cached vanilla results")
    parser.add_argument("--n-tasks", type=int, default=50, help="Number of MBPP tasks to evaluate (max 257 for sanitized test)")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--out", type=str, default="results/stage0/glm_mbpp_results.json")
    args = parser.parse_args()

    print(">>> Loading MBPP (sanitized, test split)...")
    ds = load_dataset("mbpp", "sanitized", split="test")
    tasks = [ds[i] for i in range(min(args.n_tasks, len(ds)))]
    print(f">>> Loaded {len(tasks)} tasks.")

    all_res = {}

    # 1. Run Vanilla Baseline
    if not args.skip_vanilla:
        print("\n>>> STAGE 1: Testing Vanilla Baseline (r=0)...")
        srv_vanilla = start_server(args.vanilla_model, loop_spec="off", port=args.port, lora_path="")
        try:
            all_res["vanilla"] = evaluate_tasks(args.port, tasks, "Vanilla Baseline")
        finally:
            srv_vanilla.terminate()
            srv_vanilla.wait()
            kill_port(args.port)
            time.sleep(1)
    elif args.cached_vanilla and os.path.exists(args.cached_vanilla):
        with open(args.cached_vanilla) as f:
            prev = json.load(f)
            all_res["vanilla"] = prev["vanilla"]
            print(f"[vanilla] Reusing {len(all_res['vanilla']['results'])} cached vanilla task results")

    # 2. Run Recurrent Model
    mode_label = f"Recurrent [{args.loop_spec}]" + (f" + LoRA ({os.path.basename(args.lora_path)})" if args.lora_path else "")
    if args.prefill_only:
        mode_label += " (Prefill-Only)"

    print(f"\n>>> STAGE 2: Testing {mode_label}...")
    srv_rec = start_server(args.recurrent_model, loop_spec=args.loop_spec, port=args.port, lora_path=args.lora_path, prefill_only=args.prefill_only)
    try:
        all_res["recurrent"] = evaluate_tasks(args.port, tasks, mode_label)
    finally:
        srv_rec.terminate()
        srv_rec.wait()
        kill_port(args.port)
        time.sleep(1)

    # 3. Compare Results
    if "vanilla" in all_res:
        vanilla_dict = {r["task_id"]: r["status"] for r in all_res["vanilla"]["results"]}
        rec_dict = {r["task_id"]: r["status"] for r in all_res["recurrent"]["results"]}

        gained = [tid for tid, s in rec_dict.items() if s == "PASS" and vanilla_dict.get(tid) == "FAIL"]
        lost = [tid for tid, s in rec_dict.items() if s == "FAIL" and vanilla_dict.get(tid) == "PASS"]
        net_gain = len(gained) - len(lost)

        print("\n=======================================================")
        print("   MBPP BENCHMARK SUMMARY")
        print("=======================================================")
        print(f" Vanilla Pass@1  : {all_res['vanilla']['passed']}/{all_res['vanilla']['total']} ({all_res['vanilla']['pass_rate_pct']}%)")
        print(f" Recurrent Pass@1: {all_res['recurrent']['passed']}/{all_res['recurrent']['total']} ({all_res['recurrent']['pass_rate_pct']}%)")
        print(f" Gained (FAIL -> PASS): {gained} (+{len(gained)})")
        print(f" Lost   (PASS -> FAIL): {lost} (-{len(lost)})")
        print(f" Net Gain             : {net_gain:+d}")
        print(f" Results saved to: {args.out}\n")

        all_res["comparison"] = {
            "gained_tasks": gained,
            "lost_tasks": lost,
            "net_gain": net_gain
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
