#!/usr/bin/env python3
"""
Systematic Probe of Middle Layers and Layer Pairs for GLM-4.7-Flash.
Evaluates both distributional stability (llama-recurrence-audit)
and task accuracy on HumanEval tasks that failed on Vanilla.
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
        time.sleep(0.4)
    return False


def start_server(model_path: str, loop_spec: str, port: int) -> subprocess.Popen:
    kill_port(port)
    time.sleep(0.3)

    env = os.environ.copy()
    if loop_spec:
        env["LLAMA_LOOP_LAYERS"] = loop_spec
    else:
        env["LLAMA_LOOP_LAYERS"] = "off"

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
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_healthy(port, timeout=60):
        proc.terminate()
        raise RuntimeError(f"llama-server failed to start on port {port}")
    return proc


def complete(port: int, prompt: str, max_tokens: int = 256) -> str:
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stop": ["\ndef ", "\nclass ", "\nif __name__", "\n# Test", "```"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode())
    return res.get("content", "")


def clean_code(raw_completion: str) -> str:
    code = raw_completion
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]
    return code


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


def run_audit(model_path: str, loop_spec: str) -> dict:
    cmd = [
        "./llama.cpp/build/bin/llama-recurrence-audit",
        "-m", model_path,
        "--text", "data/unified_val_corpus.txt",
        "--n-prefill", "512",
        "--n-decode", "64",
        "--custom-loops", loop_spec,
    ]
    res = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()
    m_dnll = re.search(r"\|\s*([+-]\d+\.\d+)\s*\|\s*(\d+\.\d+)\s*\|\s*(\d+\.\d+)%", res)
    if m_dnll:
        dnll = float(m_dnll.group(1))
        kl = float(m_dnll.group(2))
        top1 = float(m_dnll.group(3))
        return {"dnll": dnll, "kl": kl, "top1": top1}
    return {"dnll": 0.0, "kl": 0.0, "top1": 0.0}


def main():
    parser = argparse.ArgumentParser(description="Probe Middle Layers of GLM-4.7-Flash")
    parser.add_argument("--model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-recurrent.gguf")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--out", type=str, default="results/stage0/middle_layers_probe.json")
    args = parser.parse_args()

    ds = load_dataset("openai/openai_humaneval", split="test")

    # The 10 tasks that failed on vanilla
    failed_indices = [6, 10, 11, 13, 15, 16, 17, 18, 23, 24]
    failed_tasks = [ds[i] for i in failed_indices]

    # Candidate middle layer configurations
    configs = [
        # Singles
        "14:1:0.10",
        "16:1:0.10",
        "20:1:0.10",
        "22:1:0.10",
        "24:1:0.10",
        "28:1:0.10",
        # Pairs
        "14:1:0.08,22:1:0.08",
        "16:1:0.08,22:1:0.08",
        "14:1:0.08,24:1:0.08",
        "20:1:0.08,24:1:0.08",
        "22:1:0.08,24:1:0.08",
    ]

    print(f"\n=========================================================================================")
    print(f" PROBING MIDDLE LAYERS ON {len(configs)} CONFIGURATIONS (Failed Tasks: {len(failed_tasks)})")
    print(f"=========================================================================================")

    all_results = []

    for cfg in configs:
        print(f"\n--- Testing Config: [{cfg}] ---")
        t0 = time.time()
        audit_res = run_audit(args.model, cfg)
        print(f"  [Audit] dNLL: {audit_res['dnll']:+.4f} | KL: {audit_res['kl']:.4f} | Top-1: {audit_res['top1']:.1f}%")

        srv = start_server(args.model, cfg, args.port)
        task_passes = []
        try:
            for t in failed_tasks:
                task_id = t["task_id"]
                raw = complete(args.port, t["prompt"])
                code_body = clean_code(raw)
                full_code = t["prompt"] + code_body + "\n" + t["test"] + f"\ncheck({t['entry_point']})\n"
                ok = run_code_with_timeout(full_code, timeout_sec=3.0)
                if ok:
                    print(f"  >>> FLIPPED TO PASS! Task {task_id}")
                    task_passes.append(task_id)
        finally:
            srv.terminate()
            srv.wait()
            kill_port(args.port)

        n_flipped = len(task_passes)
        elapsed = time.time() - t0
        print(f"  -> Solved previously failed tasks: {n_flipped}/{len(failed_tasks)} ({task_passes}) [{elapsed:.1f}s]")

        all_results.append({
            "config": cfg,
            "audit": audit_res,
            "flipped_to_pass_count": n_flipped,
            "flipped_tasks": task_passes,
            "elapsed_sec": round(elapsed, 1),
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n=========================================================================================")
    print("   PROBING SUMMARY TABLE")
    print("=========================================================================================")
    print(f"{'Config':<25} | {'dNLL':<8} | {'Top1':<7} | {'KL':<7} | {'Flipped Passes':<15}")
    print("-" * 70)
    for r in all_results:
        cfg = r["config"]
        dn = r["audit"]["dnll"]
        t1 = r["audit"]["top1"]
        kl = r["audit"]["kl"]
        fl = f"{r['flipped_to_pass_count']} tasks ({','.join(r['flipped_tasks']) if r['flipped_tasks'] else 'none'})"
        print(f"{cfg:<25} | {dn:+7.4f} | {t1:5.1f}% | {kl:7.4f} | {fl}")

    print(f"\nSaved full results to {args.out}\n")


if __name__ == "__main__":
    main()
