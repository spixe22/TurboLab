#!/usr/bin/env python3
"""
HumanEval Benchmark Evaluator for Qwen3.6-35B-A3B:
Compares Vanilla Baseline vs Surgically Patched Recurrent Model ([7:1:0.15, 10:1:0.15])
on functional Pass@1 accuracy with sandboxed execution.
"""

import argparse
import json
import multiprocessing
import os
import re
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
    print(f"[server] Launching (loops={loop_spec}): {' '.join(cmd)}")
    log_f = open(f"llama_server_humaneval_{port}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    if not wait_healthy(port, timeout=60):
        proc.terminate()
        raise RuntimeError("llama-server failed to start healthy")
    print(f"[server] Ready on port {port}")
    return proc


def complete(port: int, prompt: str, entry_point: str = "", max_tokens: int = 384) -> str:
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
        "stop": ["<|user|>", "<|assistant|>", "<|endoftext|>", "\n# Test", "\n# Example", "\nif __name__ == '__main__':"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode())
    return res.get("content", "")


def clean_code(prompt: str, raw_completion: str, entry_point: str = "") -> str:
    code = raw_completion.strip()
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]

    for stop_str in ["\n# Test", "\n# Example", "\nprint(", "\nif __name__ == '__main__':"]:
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


def evaluate_tasks(port: int, tasks: list, mode_name: str, max_tokens: int = 384) -> dict:
    passed = 0
    results = []

    print(f"\n=======================================================")
    print(f"   Evaluating HumanEval: {mode_name} ({len(tasks)} tasks)")
    print(f"=======================================================")

    for i, t in enumerate(tasks):
        task_id = t["task_id"]
        prompt = t["prompt"]
        entry = t["entry_point"]
        test = t["test"]

        t0 = time.time()
        raw = complete(port, prompt, entry_point=entry, max_tokens=max_tokens)
        dt = time.time() - t0

        code_body = clean_code(prompt, raw, entry_point=entry)
        if f"def {entry}(" in code_body:
            prompt_prefix = prompt.split(f"def {entry}(")[0].strip()
            if prompt_prefix:
                full_exec_code = prompt_prefix + "\n\n" + code_body + "\n" + test + f"\ncheck({entry})\n"
            else:
                full_exec_code = code_body + "\n" + test + f"\ncheck({entry})\n"
        else:
            full_exec_code = prompt + code_body + "\n" + test + f"\ncheck({entry})\n"

        ok = run_code_with_timeout(full_exec_code, timeout_sec=4.0)
        if ok:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"[{mode_name}] Task {i+1:2d}/{len(tasks)}: {task_id:15s} -> {status} ({dt:.2f}s)")
        results.append({
            "task_id": task_id,
            "status": status,
            "time_sec": round(dt, 2),
            "completion": code_body[:100] + "..." if len(code_body) > 100 else code_body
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
    parser = argparse.ArgumentParser(description="HumanEval Pass@1 Evaluator")
    parser.add_argument("--vanilla-model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--recurrent-model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--loop-spec", type=str, default="16:1:0.08,22:1:0.08,24:1:0.08")
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--prefill-only", action="store_true", help="Enable prefill-only recurrence (thinking phase only)")
    parser.add_argument("--skip-vanilla", action="store_true", help="Skip vanilla baseline run if already evaluated")
    parser.add_argument("--cached-vanilla", type=str, default="", help="Path to json with cached vanilla results")
    parser.add_argument("--extra-env", action="append", default=[], help="Extra env KEY=VALUE pairs for recurrent server")
    parser.add_argument("--max-tokens", type=int, default=384, help="Max tokens per completion")
    parser.add_argument("--n-tasks", type=int, default=20, help="Number of HumanEval tasks to evaluate")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--out", type=str, default="results/stage0/humaneval_pass1_results.json")
    args = parser.parse_args()

    extra_env = {}
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [ds[i] for i in range(min(args.n_tasks, len(ds)))]

    all_res = {}

    def run_batched(model_path, loop_spec, lora_path, prefill_only, mode_name, batch_size=40, run_extra_env=None):
        all_results = []
        passed_total = 0
        n_batches = (len(tasks) + batch_size - 1) // batch_size
        for b_idx in range(n_batches):
            chunk = tasks[b_idx * batch_size : (b_idx + 1) * batch_size]
            print(f"\n--- Batch {b_idx + 1}/{n_batches} ({len(chunk)} tasks, range {b_idx * batch_size}..{b_idx * batch_size + len(chunk) - 1}) ---")
            srv = start_server(model_path, loop_spec=loop_spec, port=args.port, lora_path=lora_path, prefill_only=prefill_only, extra_env=run_extra_env)
            try:
                res = evaluate_tasks(args.port, chunk, f"{mode_name} [batch {b_idx + 1}/{n_batches}]", max_tokens=args.max_tokens)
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

    # 1. Run Vanilla Baseline
    if not args.skip_vanilla:
        print("\n>>> STAGE 1: Testing Vanilla Baseline (r=0)...")
        all_res["vanilla"] = run_batched(args.vanilla_model, loop_spec="off", lora_path="", prefill_only=False, mode_name="Vanilla Baseline", batch_size=40)
    elif args.cached_vanilla and os.path.exists(args.cached_vanilla):
        with open(args.cached_vanilla) as f:
            prev = json.load(f)
            all_res["vanilla"] = prev["vanilla"]
            print(f"[vanilla] Reusing {len(all_res['vanilla']['results'])} cached vanilla task results (Pass@1: {all_res['vanilla']['pass_rate_pct']}%)")
    else:
        ref_path = "results/stage0/glm_humaneval_50_joint_16_22_24.json"
        if os.path.exists(ref_path):
            with open(ref_path) as f:
                prev = json.load(f)
                all_res["vanilla"] = prev["vanilla"]
                print(f"[vanilla] Reusing {len(all_res['vanilla']['results'])} cached vanilla task results (Pass@1: {all_res['vanilla']['pass_rate_pct']}%)")

    # 2. Run Recurrent Model
    mode_label = f"Recurrent [{args.loop_spec}]" + (f" + LoRA ({os.path.basename(args.lora_path)})" if args.lora_path else "")
    if extra_env:
        mode_label += f" {extra_env}"
    print(f"\n>>> STAGE 2: Testing {mode_label}...")
    all_res["recurrent"] = run_batched(args.recurrent_model, loop_spec=args.loop_spec, lora_path=args.lora_path, prefill_only=args.prefill_only, mode_name=mode_label, batch_size=40, run_extra_env=extra_env)

    # Compute diff breakdown
    v_results = {r["task_id"]: r["status"] for r in all_res["vanilla"]["results"]}
    r_results = {r["task_id"]: r["status"] for r in all_res["recurrent"]["results"]}
    gained = [t for t in v_results if v_results[t] == "FAIL" and r_results.get(t) == "PASS"]
    lost   = [t for t in v_results if v_results[t] == "PASS" and r_results.get(t) == "FAIL"]

    all_res["comparison"] = {
        "gained_tasks": gained,
        "lost_tasks": lost,
        "net_gain": len(gained) - len(lost),
    }

    # Save summary
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_res, f, indent=2)

    print(f"\n=======================================================")
    print(f"   HUMANEVAL BENCHMARK SUMMARY")
    print(f"=======================================================")
    print(f" Vanilla Pass@1  : {all_res['vanilla']['passed']}/{all_res['vanilla']['total']} ({all_res['vanilla']['pass_rate_pct']:.1f}%)")
    print(f" Recurrent Pass@1: {all_res['recurrent']['passed']}/{all_res['recurrent']['total']} ({all_res['recurrent']['pass_rate_pct']:.1f}%)")
    print(f" Gained (FAIL -> PASS): {gained} (+{len(gained)})")
    print(f" Lost   (PASS -> FAIL): {lost} (-{len(lost)})")
    print(f" Net Gain             : {len(gained) - len(lost)}")
    print(f" Results saved to: {args.out}\n")


if __name__ == "__main__":
    main()
