#!/usr/bin/env python3
"""
BigCodeBench Evaluator for GLM-4.7-Flash:
Evaluates real-world Python programming capabilities on BigCodeBench (June 2024),
comparing Vanilla Baseline vs 13-Layer Recurrent Middle Cascade (16..28).
"""

import argparse
import ast
import importlib
import json
import multiprocessing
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
    log_f = open(f"llama_server_bigcode_{port}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    if not wait_healthy(port, timeout=60):
        proc.terminate()
        raise RuntimeError("llama-server failed to start healthy")
    return proc


def complete(port: int, prompt: str, max_tokens: int = 512) -> str:
    url = f"http://127.0.0.1:{port}/completion"
    instruct_prompt = (
        f"[gMASK]<sop><|user|>\n"
        f"Complete this Python function. Return ONLY the code implementation, no explanation:\n"
        f"{prompt}\n"
        f"<|assistant|>\n"
    )
    payload = {
        "prompt": instruct_prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stop": ["<|user|>", "<|assistant|>", "<|endoftext|>", "\n# Test", "\nclass TestCases"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode())
    return res.get("content", "")


def clean_code(prompt: str, raw_completion: str, entry_point: str = "task_func") -> str:
    code = raw_completion.strip()
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]

    for stop_str in ["\n# Test", "\nclass TestCases", "\nif __name__ == '__main__':"]:
        if stop_str in code:
            code = code.split(stop_str)[0]

    code = code.strip()
    if f"def {entry_point}(" in code:
        # Prompt imports & docstring prefix
        prefix = prompt.split(f"def {entry_point}(")[0].strip()
        if prefix:
            return prefix + "\n\n" + code
        return code
    return prompt + "\n" + code


def run_unittest_with_timeout(full_code: str, timeout_sec: float = 6.0) -> bool:
    def target(conn):
        try:
            import unittest
            exec_globals = {}
            exec(full_code, exec_globals)
            test_case = exec_globals.get("TestCases")
            if not test_case:
                conn.send(False)
                return
            suite = unittest.TestLoader().loadTestsFromTestCase(test_case)
            res = unittest.TextTestRunner(verbosity=0).run(suite)
            conn.send(res.wasSuccessful())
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


def get_supported_tasks(limit: int = 40):
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.2")
    supported = []
    for item in ds:
        raw_libs = item.get("libs", [])
        if isinstance(raw_libs, str):
            try:
                libs = ast.literal_eval(raw_libs)
            except Exception:
                libs = [raw_libs]
        else:
            libs = raw_libs or []

        missing = False
        for lib in libs:
            try:
                importlib.import_module(lib)
            except Exception:
                missing = True
                break
        if not missing:
            supported.append(item)
            if len(supported) >= limit:
                break
    return supported


def evaluate_tasks(port: int, tasks: list, mode_name: str, max_tokens: int = 512) -> dict:
    passed = 0
    results = []

    print(f"\n=======================================================")
    print(f"   Evaluating BigCodeBench: {mode_name} ({len(tasks)} tasks)")
    print(f"=======================================================")

    for i, t in enumerate(tasks):
        task_id = t["task_id"]
        prompt = t["complete_prompt"]
        entry = t.get("entry_point", "task_func")
        test = t["test"]

        t0 = time.time()
        raw = complete(port, prompt, max_tokens=max_tokens)
        dt = time.time() - t0

        code = clean_code(prompt, raw, entry_point=entry)
        full_code = code + "\n\n" + test

        ok = run_unittest_with_timeout(full_code, timeout_sec=6.0)
        if ok:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"[{mode_name}] Task {i+1:2d}/{len(tasks)}: {task_id:18s} -> {status} ({dt:.2f}s)")
        results.append({
            "task_id": task_id,
            "status": status,
            "time_sec": round(dt, 2),
            "completion": code[:100] + "..." if len(code) > 100 else code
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
    parser = argparse.ArgumentParser(description="BigCodeBench Evaluator")
    parser.add_argument("--model-path", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--loop-spec", type=str, default="")
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--skip-vanilla", action="store_true")
    parser.add_argument("--cached-vanilla", type=str, default="")
    parser.add_argument("--extra-env", action="append", default=[], help="Extra env KEY=VALUE pairs for recurrent server")
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--out", type=str, default="results/stage0/bigcodebench_results.json")
    args = parser.parse_args()

    extra_env = {}
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v

    print(f"Loading supported BigCodeBench tasks (target: {args.n_tasks})...")
    tasks = get_supported_tasks(limit=args.n_tasks)
    print(f"Loaded {len(tasks)} valid tasks with installed dependencies.")

    def run_batched(model_path, loop_spec, lora_path, prefill_only, mode_name, batch_size=20, run_extra_env=None):
        all_results = []
        passed_total = 0
        n_batches = (len(tasks) + batch_size - 1) // batch_size
        for b_idx in range(n_batches):
            chunk = tasks[b_idx * batch_size : (b_idx + 1) * batch_size]
            print(f"\n--- Batch {b_idx + 1}/{n_batches} ({len(chunk)} tasks) ---")
            srv = start_server(model_path, loop_spec=loop_spec, port=args.port, lora_path=lora_path, prefill_only=prefill_only, extra_env=run_extra_env)
            try:
                res = evaluate_tasks(args.port, chunk, f"{mode_name} [batch {b_idx + 1}/{n_batches}]")
                passed_total += res["passed"]
                all_results.extend(res["results"])
            finally:
                srv.terminate()
                srv.wait()
                kill_port(args.port)
                time.sleep(1)
        pass_rate = (passed_total / len(tasks)) * 100.0 if tasks else 0.0
        return {
            "mode": mode_name,
            "total": len(tasks),
            "passed": passed_total,
            "pass_rate_pct": pass_rate,
            "results": all_results,
        }

    all_res = {}

    # 1. Run Vanilla Baseline
    if args.skip_vanilla and args.cached_vanilla and os.path.exists(args.cached_vanilla):
        with open(args.cached_vanilla) as f:
            all_res["vanilla"] = json.load(f)["vanilla"]
            print(f"[vanilla] Reusing {len(all_res['vanilla']['results'])} cached vanilla tasks (Pass@1: {all_res['vanilla']['pass_rate_pct']:.1f}%)")
    else:
        print("\n>>> STAGE 1: Testing Vanilla Baseline (r=0)...")
        all_res["vanilla"] = run_batched(args.model_path, loop_spec="off", lora_path="", prefill_only=False, mode_name="Vanilla Baseline", batch_size=20)

    # 2. Run Recurrent Model
    mode_label = f"Recurrent [{args.loop_spec}]" + (f" + LoRA ({os.path.basename(args.lora_path)})" if args.lora_path else "")
    if extra_env:
        mode_label += f" {extra_env}"
    print(f"\n>>> STAGE 2: Testing {mode_label}...")
    all_res["recurrent"] = run_batched(args.model_path, loop_spec=args.loop_spec, lora_path=args.lora_path, prefill_only=args.prefill_only, mode_name=mode_label, batch_size=20, run_extra_env=extra_env)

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
    print(f"   BIGCODEBENCH BENCHMARK SUMMARY")
    print(f"=======================================================")
    print(f" Vanilla Pass@1  : {all_res['vanilla']['passed']}/{all_res['vanilla']['total']} ({all_res['vanilla']['pass_rate_pct']:.1f}%)")
    print(f" Recurrent Pass@1: {all_res['recurrent']['passed']}/{all_res['recurrent']['total']} ({all_res['recurrent']['pass_rate_pct']:.1f}%)")
    print(f" Gained (FAIL -> PASS): {gained} (+{len(gained)})")
    print(f" Lost   (PASS -> FAIL): {lost} (-{len(lost)})")
    print(f" Net Gain             : {len(gained) - len(lost)}")
    print(f" Results saved to: {args.out}\n")


if __name__ == "__main__":
    main()
