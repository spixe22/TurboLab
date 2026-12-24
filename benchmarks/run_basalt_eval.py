#!/usr/bin/env python3
"""
TurboLab Basalt Real-World Baseline Evaluator
Evaluates Basalt v0.11.0 KV modes on HumanEval (25 tasks, Python unit-tested)
and CRUXEval-O (25 tasks, exact output prediction) against live `basalt serve`.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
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

def wait_health(port: int, proc: subprocess.Popen, log_lines: list[str], timeout: float = 120.0) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = "".join(log_lines[-30:])
            raise RuntimeError(f"basalt serve exited early rc={proc.returncode}:\n{tail}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"basalt serve on port {port} did not become healthy within {timeout}s")

def chat_complete(port: int, prompt: str, max_tokens: int = 384) -> tuple[str, float]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    t0 = time.time()
    r = requests.post(url, json=payload, timeout=180)
    dt = max(1e-6, time.time() - t0)
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"].get("content") or ""
    # Prefer server-reported timings if present, else fallback to completion_tokens / wall
    timings = data.get("timings") or {}
    if timings.get("predicted_per_second"):
        tps = float(timings["predicted_per_second"])
    else:
        comp_toks = data.get("usage", {}).get("completion_tokens", 0)
        tps = float(comp_toks) / dt if comp_toks else 0.0
    return content, tps

def extract_python_code(text: str, prompt_stub: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    code = m.group(1) if m else text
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
            "with no explanations or tests.\n\n```python\n" + prompt_stub + "\n```"
        )
        try:
            reply, tps = chat_complete(port, user_msg, max_tokens=384)
            code = extract_python_code(reply, prompt_stub)
            full_script = code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
            ok = run_python_test(full_script)
        except Exception as e:
            ok = False
            tps = 0.0
            print(f"  [ERR] {tid}: {e}", flush=True)
        if ok:
            passed += 1
        if tps > 0:
            tps_list.append(tps)
        details.append({"task_id": tid, "passed": ok, "tps": round(tps, 2)})
    wall = time.time() - t0
    avg_tps = sum(tps_list) / len(tps_list) if tps_list else 0.0
    return {
        "n": len(tasks),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(tasks), 2),
        "avg_decode_tps": round(avg_tps, 2),
        "wall_sec": round(wall, 2),
        "details": details,
    }

def normalize_py_val(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python|text)?\s*\n?(.*?)```", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        s = lines[-1]
    s = re.sub(r"^(output|answer|result)\s*[:=]\s*", "", s, flags=re.IGNORECASE).strip()
    return s

def check_crux_match(pred: str, gold: str) -> bool:
    p = normalize_py_val(pred)
    g = gold.strip()
    if p == g:
        return True
    try:
        return eval(p, {"__builtins__": {}}) == eval(g, {"__builtins__": {}})
    except Exception:
        return False

def eval_cruxeval(port: int, tasks) -> dict:
    passed = 0
    tps_list = []
    details = []
    t0 = time.time()
    for item in tasks:
        cid = item["id"]
        user_msg = (
            "Predict the exact Python return value of the function call below.\n"
            "Output ONLY the exact Python literal (e.g. [1, 2] or 'abc' or 42), nothing else.\n\n"
            f"```python\n{item['code']}\n\nprint(f({item['input']}))\n```"
        )
        try:
            reply, tps = chat_complete(port, user_msg, max_tokens=128)
            ok = check_crux_match(reply, item["output"])
        except Exception as e:
            ok = False
            tps = 0.0
            print(f"  [ERR] crux/{cid}: {e}", flush=True)
        if ok:
            passed += 1
        if tps > 0:
            tps_list.append(tps)
        details.append({"id": cid, "passed": ok, "tps": round(tps, 2)})
    wall = time.time() - t0
    avg_tps = sum(tps_list) / len(tps_list) if tps_list else 0.0
    return {
        "n": len(tasks),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(tasks), 2),
        "avg_decode_tps": round(avg_tps, 2),
        "wall_sec": round(wall, 2),
        "details": details,
    }

def parse_startup_metrics(log_lines: list[str]) -> dict:
    txt = "".join(log_lines)
    kv_bytes = 0
    m = re.search(r"kv cuda0\s+(\d+)\s+(\d+)", txt)
    if m:
        kv_bytes = int(m.group(1))
    slots = 0
    slots_gib = 0.0
    m2 = re.search(r"expert cache\s+(\d+)\s+slots,\s+([\d.]+)\s+GiB", txt)
    if m2:
        slots = int(m2.group(1))
        slots_gib = float(m2.group(2))
    vram_pct = 0
    m3 = re.search(r"experts live in VRAM\s+[\d.]+\s+GiB\s+\((\d+)%\)", txt)
    if m3:
        vram_pct = int(m3.group(1))
    return {
        "kv_bytes": kv_bytes,
        "kv_gib": round(kv_bytes / (1024 ** 3), 3),
        "expert_slots_vram": slots,
        "expert_vram_gib": slots_gib,
        "expert_vram_pct": vram_pct,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-dir", default="/mnt/SmallSSD/Repos/basalt-turbolab")
    ap.add_argument("--model", default="/home/work/Models/Qwen4-35B-A3B-NVFP4.basalt")
    ap.add_argument("--profile", default="data/profiles/qwen4exp-40x256.prof")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--n-humaneval", type=int, default=25)
    ap.add_argument("--n-cruxeval", type=int, default=25)
    ap.add_argument("--out", default="/home/work/mapper_uploads/benchmarks/basalt_v011_rtx5080_qwen4_35b.json")
    args = ap.parse_args()

    print(f"Loading HumanEval ({args.n_humaneval}) and CRUXEval-O ({args.n_cruxeval})...", flush=True)
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))[: args.n_humaneval]
    cx_ds = list(load_dataset("cruxeval-org/cruxeval", split="test"))[: args.n_cruxeval]

    basalt_bin = os.path.join(args.basalt_dir, "bin", "basalt")
    kv_disk_dir = "/tmp/basalt_kv_disk_eval"

    base_args = [
        basalt_bin, "serve", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--health-loading", "503",
        "--reasoning-effort", "none",
        "--temperature", "0",
        "--max-context", "262144",
        "--kv-pool", "262144",
        "--mmap-experts",
        "--expert-profile", os.path.join(args.basalt_dir, args.profile),
    ]

    modes = [
        ("fp16_262k",       "Basalt FP16 KV (262k)",                  ["--kv", "fp16"]),
        ("int8_262k",       "Basalt INT8 KV (262k)",                  ["--kv", "int8"]),
        ("nvfp4_262k",      "Basalt NVFP4 + Hadamard KV (262k)",      ["--kv", "nvfp4"]),
        ("nvfp4_res20k",    "Basalt NVFP4 + Resident 20k (262k)",     ["--kv", "nvfp4", "--kv-resident", "20480"]),
        ("int8_disk20k",    "Basalt INT8 + Disk-Backed 20k (262k)",   ["--kv", "int8", "--kv-resident", "20480", "--kv-disk", kv_disk_dir]),
    ]

    report = {
        "engine": "basalt v0.11.0 (2b7f58cd79)",
        "hardware": "NVIDIA GeForce RTX 5080 (16 GB, compute 12.0)",
        "model": os.path.basename(args.model),
        "profile": args.profile,
        "max_context": 262144,
        "n_humaneval": args.n_humaneval,
        "n_cruxeval": args.n_cruxeval,
        "modes": {},
    }

    for key, label, extra in modes:
        print(f"\n================ {label} ================", flush=True)
        if os.path.exists(kv_disk_dir):
            shutil.rmtree(kv_disk_dir, ignore_errors=True)
        if "--kv-disk" in extra:
            os.makedirs(kv_disk_dir, exist_ok=True)

        cmd = base_args + extra
        log_lines: list[str] = []
        proc = subprocess.Popen(
            cmd,
            cwd=args.basalt_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        def _reader():
            for line in proc.stdout:
                log_lines.append(line)
        t_rd = threading.Thread(target=_reader, daemon=True)
        t_rd.start()

        try:
            wait_health(args.port, proc, log_lines, timeout=120.0)
            time.sleep(1.0)
            vram_mib = get_gpu_vram_mib()
            meta = parse_startup_metrics(log_lines)
            print(f"Server ready | VRAM={vram_mib} MiB | KV={meta['kv_gib']:.2f} GiB | Experts={meta['expert_slots_vram']} ({meta['expert_vram_pct']}%)", flush=True)

            he_res = eval_humaneval(args.port, he_ds)
            print(f"  HumanEval  : {he_res['passed']}/{he_res['n']} ({he_res['pass_at_1']}%) @ {he_res['avg_decode_tps']} tok/s ({he_res['wall_sec']}s)", flush=True)

            cx_res = eval_cruxeval(args.port, cx_ds)
            print(f"  CRUXEval-O : {cx_res['passed']}/{cx_res['n']} ({cx_res['pass_at_1']}%) @ {cx_res['avg_decode_tps']} tok/s ({cx_res['wall_sec']}s)", flush=True)

            report["modes"][key] = {
                "label": label,
                "vram_mib": vram_mib,
                **meta,
                "humaneval": he_res,
                "cruxeval": cx_res,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            time.sleep(1.5)

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)

    if os.path.exists(kv_disk_dir):
        shutil.rmtree(kv_disk_dir, ignore_errors=True)
    print(f"\nALL 5 BASALT MODES COMPLETE -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
