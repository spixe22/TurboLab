#!/usr/bin/env python3
"""
Benchmark runner comparing LSA (Latent Sparse Attention) vs Vanilla in llama.cpp
on SWE-bench Sphinx instances.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional
from datasets import load_dataset


DEFAULT_MODEL = "./models/Qwen3.6-12B-IQ-Ultra-GGUF/Qwen3.6-12B-IQ-Q4_K_M.gguf"
DEFAULT_LSA_PROJ = "models/qwen_lsa.gguf"
DEFAULT_LLAMA_SERVER = "./llama.cpp/build/bin/llama-server"
DEFAULT_DATASET = "xiaoy1028/SWE-bench_Lite_bm25_100k"


def kill_process_on_port(port: int):
    """Find and terminate any process listening on given port."""
    try:
        out = subprocess.check_output(["lsof", "-t", f"-i:{port}"]).decode().strip()
        if out:
            pids = [int(p) for p in out.splitlines()]
            for pid in pids:
                print(f"[Port Cleanup] Terminating PID {pid} listening on port {port}...")
                try:
                    os.kill(pid, signal.SIGTERM)
                    time.sleep(1)
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except subprocess.CalledProcessError:
        pass


def wait_for_server(port: int, timeout_sec: int = 120) -> bool:
    """Poll http://127.0.0.1:{port}/health until 200 OK."""
    start = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - start < timeout_sec:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode())
                    if data.get("status") == "ok":
                        return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    return False


def start_llama_server(
    mode: str,
    server_bin: str,
    model_path: str,
    lsa_proj: str,
    lsa_top_k: int,
    port: int,
    ctx_size: int = 32768,
    ngl: int = 99,
    recurrent_lsa_proj: str = "models/qwen35moe_recurrent_lsa.gguf",
    loop_layers: str = "31:1:0.12,39:1:0.15",
    recurrent_lora: str = "config/recurrent_lora_35b.bin",
) -> subprocess.Popen:
    """Launch llama-server in vanilla, static LSA, or Recurrent D-LSA Transformer mode."""
    kill_process_on_port(port)
    time.sleep(1)

    cmd = [
        server_bin,
        "-m", model_path,
        "-ngl", str(ngl),
        "-c", str(ctx_size),
        "--port", str(port),
        "-np", "1",
        "--no-cache-prompt",
        "--slot-prompt-similarity", "0.0",
    ]

    env = os.environ.copy()

    if mode == "lsa":
        cmd.extend([
            "--lsa-projections", lsa_proj,
            "--lsa-top-k", str(lsa_top_k),
        ])
        env["LLAMA_LOOP_LAYERS"] = "off"
    elif mode == "recurrent_dlsa":
        cmd.extend([
            "--lsa-projections", recurrent_lsa_proj,
            "--lsa-top-k", str(lsa_top_k),
        ])
        env["LLAMA_LOOP_LAYERS"] = loop_layers
        env["LLAMA_RECURRENT_LORA"] = recurrent_lora
        env["LLAMA_RECURRENT_LORA_ENABLE"] = "1"
        env["LLAMA_RECURRENT_DLSA_ATTN"] = "1"
    else:
        env["LLAMA_LOOP_LAYERS"] = "off"

    print(f"[{mode.upper()}] Starting server: {' '.join(cmd)}")
    log_file = open(f"llama_server_{mode}.log", "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )

    if not wait_for_server(port, timeout_sec=90):
        proc.terminate()
        raise RuntimeError(f"Server {mode} failed to become healthy within timeout. See llama_server_{mode}.log")

    print(f"[{mode.upper()}] Server ready on http://127.0.0.1:{port}")
    return proc


def stop_llama_server(proc: subprocess.Popen, port: int):
    """Gracefully shutdown server process."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    kill_process_on_port(port)
    time.sleep(1)


def query_completion(port: int, prompt: str, max_tokens: int = 512, temp: float = 0.0, ignore_eos: bool = True) -> Dict[str, Any]:
    """Send prompt to /completion and retrieve response + C++ timings."""
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temp,
        "seed": 42,
        "ignore_eos": ignore_eos,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        t1 = time.time()

        timings = res.get("timings", {})
        return {
            "wall_time_sec": round(t1 - t0, 3),
            "prompt_tokens": timings.get("prompt_n", res.get("tokens_evaluated", 0)),
            "prompt_ms": timings.get("prompt_ms", 0.0),
            "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
            "pred_tokens": timings.get("predicted_n", res.get("tokens_predicted", 0)),
            "pred_ms": timings.get("predicted_ms", 0.0),
            "pred_tps": round(timings.get("predicted_per_second", 0.0), 2),
            "content": res.get("content", ""),
            "error": None,
        }
    except Exception as exc:
        t1 = time.time()
        print(f"  [ERROR] query_completion failed: {exc}")
        return {
            "wall_time_sec": round(t1 - t0, 3),
            "prompt_tokens": 0,
            "prompt_ms": 0.0,
            "prompt_tps": 0.0,
            "pred_tokens": 0,
            "pred_ms": 0.0,
            "pred_tps": 0.0,
            "content": "",
            "error": str(exc),
        }


def extract_patch(text: str) -> str:
    """Extract diff/patch block from generated output."""
    if "```diff" in text:
        parts = text.split("```diff")
        patch = parts[1].split("```")[0].strip()
        return patch
    elif "diff --git" in text:
        idx = text.find("diff --git")
        return text[idx:].strip()
    return text.strip()


def compute_char_overlap(pred_patch: str, gold_patch: str) -> float:
    """Simple token/character overlap metric (Jaccard similarity on non-empty lines)."""
    p_lines = {l.strip() for l in pred_patch.splitlines() if l.strip()}
    g_lines = {l.strip() for l in gold_patch.splitlines() if l.strip()}
    if not g_lines:
        return 0.0
    intersection = p_lines.intersection(g_lines)
    return round(len(intersection) / len(g_lines), 4)


def run_benchmark(
    instances: List[Dict[str, Any]],
    modes: List[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Execute evaluation for all modes on the given tasks."""
    if args.output_json and os.path.exists(args.output_json):
        try:
            with open(args.output_json, "r") as f:
                all_results = json.load(f)
        except Exception:
            all_results = {m: [] for m in modes}
    else:
        all_results = {m: [] for m in modes}

    for mode in modes:
        print(f"\n=======================================================")
        print(f"  RUNNING BENCHMARK PHASE: {mode.upper()}")
        print(f"=======================================================")

        if mode not in all_results:
            all_results[mode] = []

        proc = start_llama_server(
            mode=mode,
            server_bin=args.server_bin,
            model_path=args.model,
            lsa_proj=args.lsa_proj,
            lsa_top_k=args.lsa_top_k,
            port=args.port,
            ctx_size=args.ctx_size,
            recurrent_lsa_proj=args.recurrent_lsa_proj,
            loop_layers=args.loop_layers,
            recurrent_lora=args.recurrent_lora,
        )

        try:
            for i, inst in enumerate(instances):
                iid = inst["instance_id"]
                gold_patch = inst.get("patch", "")
                prompt = inst["text"]
                print(f"\n[{mode.upper()}][{i+1}/{len(instances)}] Running {iid} (prompt chars: {len(prompt)})...")

                res = query_completion(
                    port=args.port,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    temp=args.temp,
                    ignore_eos=args.ignore_eos,
                )

                extracted = extract_patch(res["content"])
                has_diff = ("diff --git" in extracted) or ("--- a/" in extracted)
                overlap = compute_char_overlap(extracted, gold_patch)

                item = {
                    "instance_id": iid,
                    "prompt_tokens": res["prompt_tokens"],
                    "prompt_tps": res["prompt_tps"],
                    "pred_tokens": res["pred_tokens"],
                    "pred_tps": res["pred_tps"],
                    "wall_time_sec": res["wall_time_sec"],
                    "has_valid_diff_format": has_diff,
                    "gold_line_overlap": overlap,
                    "extracted_patch_head": extracted[:300],
                }
                all_results[mode].append(item)

                print(f"  -> Prefill: {res['prompt_tokens']} tok @ {res['prompt_tps']} t/s | Decode: {res['pred_tokens']} tok @ {res['pred_tps']} t/s | Wall: {res['wall_time_sec']}s")
                print(f"  -> Valid Diff: {has_diff} | Line Overlap with Gold: {overlap*100:.1f}%")

                # Incremental persistence
                if args.output_json:
                    with open(args.output_json, "w") as f:
                        json.dump(all_results, f, indent=2)

        finally:
            print(f"\n[{mode.upper()}] Stopping server...")
            stop_llama_server(proc, args.port)

    return all_results


def print_comparison_table(results: Dict[str, Any]):
    """Format and print comparative Markdown table."""
    vanilla_items = {x["instance_id"]: x for x in results.get("vanilla", [])}
    lsa_items = {x["instance_id"]: x for x in results.get("lsa", [])}
    instance_ids = list(vanilla_items.keys()) or list(lsa_items.keys())

    print("\n\n" + "#" * 60)
    print("### СРАВНЕНИЕ РЕЗУЛЬТАТОВ: VANILLA VS LSA (SPHINX SWE-BENCH)")
    print("#" * 60 + "\n")

    header = "| Instance ID | Context (tok) | Prefill t/s (V / LSA) | Decode t/s (V / LSA) | Speedup (Decode) | Diff Format (V / LSA) | Overlap (V / LSA) |"
    divider = "|:---|:---:|:---:|:---:|:---:|:---:|:---:|"
    print(header)
    print(divider)

    avg_v_dec = []
    avg_lsa_dec = []

    for iid in instance_ids:
        v = vanilla_items.get(iid, {})
        l = lsa_items.get(iid, {})

        ctx = v.get("prompt_tokens") or l.get("prompt_tokens", 0)
        v_pre = v.get("prompt_tps", 0.0)
        l_pre = l.get("prompt_tps", 0.0)
        v_dec = v.get("pred_tps", 0.0)
        l_dec = l.get("pred_tps", 0.0)

        if v_dec > 0:
            avg_v_dec.append(v_dec)
        if l_dec > 0:
            avg_lsa_dec.append(l_dec)

        speedup = f"{l_dec / v_dec:.2f}x" if (v_dec > 0 and l_dec > 0) else "N/A"
        v_diff = "✓" if v.get("has_valid_diff_format") else "✗"
        l_diff = "✓" if l.get("has_valid_diff_format") else "✗"
        v_ovr = f"{v.get('gold_line_overlap', 0)*100:.1f}%"
        l_ovr = f"{l.get('gold_line_overlap', 0)*100:.1f}%"

        print(f"| `{iid}` | {ctx} | {v_pre:.1f} / {l_pre:.1f} | **{v_dec:.1f}** / **{l_dec:.1f}** | **{speedup}** | {v_diff} / {l_diff} | {v_ovr} / {l_ovr} |")

    if avg_v_dec and avg_lsa_dec:
        mean_v = sum(avg_v_dec) / len(avg_v_dec)
        mean_l = sum(avg_lsa_dec) / len(avg_lsa_dec)
        overall_speedup = mean_l / mean_v
        print(f"\n**Средняя скорость декодирования**: Vanilla = {mean_v:.1f} t/s | LSA = {mean_l:.1f} t/s | **Ускорение LSA = {overall_speedup:.2f}x**")


def main():
    parser = argparse.ArgumentParser(description="SWE-bench Sphinx: Vanilla vs LSA Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to base GGUF model")
    parser.add_argument("--lsa-proj", default=DEFAULT_LSA_PROJ, help="Path to LSA sidecar GGUF")
    parser.add_argument("--server-bin", default=DEFAULT_LLAMA_SERVER, help="Path to llama-server binary")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="HuggingFace dataset name")
    parser.add_argument("--port", type=int, default=8080, help="Port for llama-server")
    parser.add_argument("--lsa-top-k", type=int, default=2048, help="LSA top-k gathered tokens")
    parser.add_argument("--ctx-size", type=int, default=0, help="Context size (0 = auto based on dataset)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max generated tokens per task")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--ignore-eos", action="store_true", default=True, help="Ignore EOS to measure full decode throughput")
    parser.add_argument("--num-tasks", type=int, default=2, help="Number of Sphinx tasks to benchmark")
    parser.add_argument("--recurrent-lsa-proj", default="models/qwen35moe_recurrent_lsa.gguf", help="Path to trained Recurrent D-LSA GGUF")
    parser.add_argument("--loop-layers", default="31:1:0.12,39:1:0.15", help="Recurrent D-LSA loop layers spec")
    parser.add_argument("--recurrent-lora", default="config/recurrent_lora_35b.bin", help="Path to Recurrent Micro-LoRA bin")
    parser.add_argument("--modes", nargs="+", default=["vanilla", "lsa"], help="Modes to run: vanilla, lsa, recurrent_dlsa")
    parser.add_argument("--output-json", default="benchmark_swe_sphinx_100k_results.json", help="Path to output JSON")
    args = parser.parse_args()

    if args.ctx_size == 0:
        if "100k" in args.dataset.lower():
            args.ctx_size = 140000
        elif "50k" in args.dataset.lower():
            args.ctx_size = 70000
        else:
            args.ctx_size = 40960
    print(f"[Config] Using context size: {args.ctx_size}")

    print(f"[Dataset] Loading {args.dataset}...")
    ds = load_dataset(args.dataset, split="test")
    sphinx_tasks = [x for x in ds if "sphinx" in x["repo"].lower()]
    print(f"[Dataset] Found {len(sphinx_tasks)} Sphinx tasks total.")

    selected = sphinx_tasks[: args.num_tasks]
    print(f"[Dataset] Selected {len(selected)} tasks for benchmark:")
    for s in selected:
        print(f"  - {s['instance_id']} ({len(s['text'])} chars)")

    results = run_benchmark(selected, args.modes, args)

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Results] Saved raw results to {args.output_json}")

    print_comparison_table(results)


if __name__ == "__main__":
    main()
