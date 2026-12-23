#!/usr/bin/env python3
"""
TurboLab Real-World Task Benchmark Runner
Evaluates 4 KV/Attention modes on HumanEval (code synthesis + unit tests)
and CRUXEval-O (Python execution output reasoning) against a live llama-server.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import requests
from datasets import load_dataset

def get_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0

def wait_health(port: int, timeout: float = 90.0) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server on port {port} did not become healthy within {timeout}s")

def chat_complete(port: int, prompt: str, max_tokens: int = 384) -> tuple[str, float]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"].get("content") or ""
    tps = data.get("timings", {}).get("predicted_per_second", 0.0)
    return content, float(tps)

def extract_python_code(text: str, prompt_stub: str) -> str:
    # Strip any <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    code = m.group(1) if m else text
    # If model returned full function definition, use it directly; else append to stub
    if "def " in code:
        return code
    return prompt_stub + "\n" + code

def run_python_test(code: str, timeout: float = 4.0) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        fname = f.name
    try:
        res = subprocess.run([sys.executable, fname], capture_output=True, timeout=timeout)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass

def eval_humaneval(port: int, tasks) -> dict:
    passed = 0
    tps_list = []
    details = []
    t0 = time.time()
    for item in tasks:
        tid = item["task_id"]
        prompt_stub = item["prompt"]
        user_msg = (
            "Complete the following Python function. Output ONLY valid Python code inside a ```python``` block, "
            "with no explanation.\n\n```python\n" + prompt_stub + "\n```"
        )
        raw, tps = chat_complete(port, user_msg, max_tokens=384)
        code = extract_python_code(raw, prompt_stub)
        full_prog = code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
        ok = run_python_test(full_prog)
        if not ok:
            # Fallback: prepend imports/stub in case model omitted helper imports
            full_prog2 = prompt_stub + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
            ok = run_python_test(full_prog2)
        if ok:
            passed += 1
        if tps > 0:
            tps_list.append(tps)
        details.append({"task_id": tid, "passed": ok, "tps": round(tps, 2)})
    wall = time.time() - t0
    return {
        "n": len(tasks),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / max(1, len(tasks)), 2),
        "avg_decode_tps": round(sum(tps_list) / max(1, len(tps_list)), 2),
        "wall_sec": round(wall, 2),
        "details": details,
    }

def eval_cruxeval(port: int, tasks) -> dict:
    passed = 0
    tps_list = []
    details = []
    t0 = time.time()
    for item in tasks:
        tid = item["id"]
        code = item["code"]
        inp = item["input"]
        expected = item["output"]
        user_msg = (
            "Given the Python function and input below, predict the EXACT return value of `f(" + inp + ")`.\n"
            "Output ONLY the exact Python literal inside ```answer``` tags (e.g. ```answer\n42\n```), nothing else.\n\n"
            "```python\n" + code + "\n```\n"
            f"Call: f({inp})"
        )
        raw, tps = chat_complete(port, user_msg, max_tokens=160)
        clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        m = re.search(r"```(?:answer|python)?\s*\n?(.*?)```", clean, flags=re.DOTALL)
        pred = (m.group(1) if m else clean).strip().splitlines()[-1].strip() if clean else ""
        # Compare via Python eval equality safely inside subprocess
        check_prog = (
            f"expected = {expected}\n"
            f"pred = {pred}\n"
            f"assert pred == expected\n"
        )
        ok = (pred == expected.strip()) or run_python_test(check_prog, timeout=2.0)
        if ok:
            passed += 1
        if tps > 0:
            tps_list.append(tps)
        details.append({"id": tid, "passed": ok, "tps": round(tps, 2)})
    wall = time.time() - t0
    return {
        "n": len(tasks),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / max(1, len(tasks)), 2),
        "avg_decode_tps": round(sum(tps_list) / max(1, len(tps_list)), 2),
        "wall_sec": round(wall, 2),
        "details": details,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--n-humaneval", type=int, default=25)
    ap.add_argument("--n-cruxeval", type=int, default=25)
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("Loading datasets (HumanEval + CRUXEval)...", flush=True)
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))[:args.n_humaneval]
    cx_ds = list(load_dataset("cruxeval-org/cruxeval", split="test"))[:args.n_cruxeval]
    print(f"Loaded {len(he_ds)} HumanEval + {len(cx_ds)} CRUXEval tasks.", flush=True)

    modes = [
        {
            "id": "baseline_f16",
            "label": "Baseline (FP16 KV, Dense)",
            "extra_args": ["-ctk", "f16", "-ctv", "f16", "-c", "16384", "-np", "1", "--no-cache-prompt"],
        },
        {
            "id": "hadamard_q4_0",
            "label": "Mode 1: Hadamard + Q4_0 KV",
            "extra_args": ["-ctk", "q4_0", "-ctv", "q4_0", "-c", "32768", "-np", "1", "--no-cache-prompt"],
        },
        {
            "id": "dlsa_q4_0",
            "label": "Mode 2: D-LSA Sparse + Q4_0 KV",
            "extra_args": [
                "-ctk", "q4_0", "-ctv", "q4_0", "-c", "32768", "-np", "1", "--no-cache-prompt",
                "--lsa-projections", args.sidecar, "--lsa-top-k", "2048",
            ],
        },
        {
            "id": "sgf_orbital_q4_0",
            "label": "Mode 3: SGF Orbital + Q4_0 KV",
            "extra_args": [
                "-ctk", "q4_0", "-ctv", "q4_0", "-c", "262144", "-np", "1", "--no-cache-prompt",
                "--sgf", "--sgf-orbital",
                "--sgf-anchor", "128", "--sgf-wells", "384", "--sgf-recalled", "128",
                "--sgf-bridge", "64", "--sgf-window", "512",
            ],
        },
    ]

    results = {
        "hardware": "NVIDIA GeForce RTX 5080 (16 GB)",
        "model": os.path.basename(args.model),
        "branch": "merge/turboquant-lsa-sgf (033c01468)",
        "n_humaneval": len(he_ds),
        "n_cruxeval": len(cx_ds),
        "modes": {},
    }

    for m in modes:
        print(f"\n=== Evaluating {m['label']} ===", flush=True)
        cmd = [
            args.server_bin,
            "-m", args.model,
            "-ngl", "99",
            "-fa", "on",
            "--reasoning-budget", "0",
            "--host", "127.0.0.1",
            "--port", str(args.port),
            *m["extra_args"],
        ]
        log_path = f"/tmp/eval_{m['id']}.log"
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_health(args.port, timeout=90.0)
            vram = get_gpu_vram_mib()
            print(f"  Server healthy | VRAM: {vram} MiB", flush=True)
            he_res = eval_humaneval(args.port, he_ds)
            print(f"  HumanEval: {he_res['passed']}/{he_res['n']} ({he_res['pass_at_1']}%) @ {he_res['avg_decode_tps']} t/s ({he_res['wall_sec']}s)", flush=True)
            cx_res = eval_cruxeval(args.port, cx_ds)
            print(f"  CRUXEval:  {cx_res['passed']}/{cx_res['n']} ({cx_res['pass_at_1']}%) @ {cx_res['avg_decode_tps']} t/s ({cx_res['wall_sec']}s)", flush=True)
            results["modes"][m["id"]] = {
                "label": m["label"],
                "vram_mib": vram,
                "humaneval": he_res,
                "cruxeval": cx_res,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(1.5)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete real-world benchmark report to {args.out}", flush=True)

if __name__ == "__main__":
    main()
