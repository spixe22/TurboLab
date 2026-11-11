#!/usr/bin/env python3
"""
Multi-Domain Long-Sequence Corpus Builder:
Integrates Microsoft LCC (Code), SWE-bench (Software Engineering),
and NuminaMath + GSM8K (Step-by-step Mathematical Reasoning & Proofs).
Shuffles samples uniformly across domains with a reproducible seed,
and partitions them cleanly into Train (70%), Val (15%), and Test (15%) splits.
"""

import argparse
import json
import os
import random
import sys
from datasets import load_dataset


def extract_math_samples(n_numina: int = 50, n_gsm8k: int = 50) -> list:
    print(f"[builder] Loading {n_numina} Olympiad Math (NuminaMath-CoT) samples...")
    samples = []
    try:
        ds_numina = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
        count = 0
        for r in ds_numina:
            prob = r.get("problem", "").strip()
            sol = r.get("solution", "").strip()
            src = r.get("source", "olympiad")
            if not prob or not sol:
                continue
            text = f"=== DOMAIN: MATHEMATICS (SOURCE: {src.upper()}) ===\n" \
                   f"# Problem Statement:\n{prob}\n\n" \
                   f"# Step-by-Step Mathematical Proof / Derivation:\n{sol}\n"
            samples.append({
                "domain": "mathematics",
                "source": f"numina_{src}",
                "text": text,
                "length_chars": len(text)
            })
            count += 1
            if count >= n_numina:
                break
    except Exception as e:
        print(f"[builder] Warning: failed loading NuminaMath: {e}")

    print(f"[builder] Loading {n_gsm8k} Multi-step Arithmetic (GSM8K) samples...")
    try:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        count = 0
        for r in ds_gsm:
            q = r.get("question", "").strip()
            a = r.get("answer", "").strip()
            if not q or not a:
                continue
            text = f"=== DOMAIN: MATHEMATICS (SOURCE: GSM8K) ===\n" \
                   f"# Question:\n{q}\n\n" \
                   f"# Detailed Mathematical Solution:\n{a}\n"
            samples.append({
                "domain": "mathematics",
                "source": "gsm8k",
                "text": text,
                "length_chars": len(text)
            })
            count += 1
            if count >= n_gsm8k:
                break
    except Exception as e:
        print(f"[builder] Warning: failed loading GSM8K: {e}")

    return samples


def extract_swe_samples(n_swe: int = 50) -> list:
    print(f"[builder] Loading {n_swe} Software Engineering (SWE-bench) samples...")
    samples = []
    try:
        ds_swe = load_dataset("princeton-nlp/SWE-bench", split="test", streaming=True)
        count = 0
        for r in ds_swe:
            repo = r.get("repo", "unknown")
            prob = r.get("problem_statement", "").strip()
            patch = r.get("patch", "").strip()
            hints = r.get("hints_text", "")
            if not prob or not patch:
                continue
            text = f"=== DOMAIN: SOFTWARE_ENGINEERING (REPO: {repo}) ===\n" \
                   f"# Issue Description / Bug Report:\n{prob}\n\n"
            if hints and len(hints) < 1000:
                text += f"# Developer Hints / Architecture Notes:\n{hints}\n\n"
            text += f"# Unified Git Patch Solution:\n{patch}\n"
            samples.append({
                "domain": "swe",
                "source": f"swe_{repo}",
                "text": text,
                "length_chars": len(text)
            })
            count += 1
            if count >= n_swe:
                break
    except Exception as e:
        print(f"[builder] Warning: failed loading SWE-bench: {e}")
    return samples


def extract_lcc_samples(n_lcc: int = 30) -> list:
    print(f"[builder] Loading {n_lcc} Long Code Completion (Microsoft LCC) modules...")
    samples = []
    try:
        ds_lcc = load_dataset("microsoft/LCC_python", split="train", streaming=True)
        count = 0
        for r in ds_lcc:
            ctx = r.get("context", "").strip()
            gt = r.get("gt", "").strip()
            if not ctx:
                continue
            text = f"=== DOMAIN: LONG_CODE_COMPLETION (PYTHON REPOSITORY MODULE) ===\n" \
                   f"{ctx}\n{gt}\n"
            samples.append({
                "domain": "lcc_code",
                "source": "microsoft_lcc",
                "text": text,
                "length_chars": len(text)
            })
            count += 1
            if count >= n_lcc:
                break
    except Exception as e:
        print(f"[builder] Warning: failed loading Microsoft LCC: {e}")
    return samples


def main():
    parser = argparse.ArgumentParser(description="Multi-Domain Long-Sequence Corpus Builder")
    parser.add_argument("--n-numina", type=int, default=50, help="NuminaMath CoT samples")
    parser.add_argument("--n-gsm8k", type=int, default=50, help="GSM8K samples")
    parser.add_argument("--n-swe", type=int, default=50, help="SWE-bench samples")
    parser.add_argument("--n-lcc", type=int, default=30, help="Microsoft LCC long modules")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="data/unified_dataset")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Extract samples across all three domains
    math_samples = extract_math_samples(args.n_numina, args.n_gsm8k)
    swe_samples = extract_swe_samples(args.n_swe)
    lcc_samples = extract_lcc_samples(args.n_lcc)

    all_samples = math_samples + swe_samples + lcc_samples
    print(f"\n[builder] Total gathered samples: {len(all_samples)}")
    print(f"  - Mathematics: {len(math_samples)} samples")
    print(f"  - SWE-bench  : {len(swe_samples)} samples")
    print(f"  - LCC Code   : {len(lcc_samples)} samples")

    # 2. Randomly shuffle uniformly
    random.seed(args.seed)
    random.shuffle(all_samples)
    print(f"[builder] Uniformly shuffled all samples with seed={args.seed}")

    # 3. Partition into Train (70%), Val (15%), Test (15%)
    n_total = len(all_samples)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)
    n_test = n_total - n_train - n_val

    splits = {
        "train": all_samples[:n_train],
        "val": all_samples[n_train : n_train + n_val],
        "test": all_samples[n_train + n_val :],
    }

    manifest = {
        "seed": args.seed,
        "total_samples": n_total,
        "splits": {}
    }

    # 4. Write output files (both plain text for llama.cpp and JSONL with metadata)
    for split_name, split_items in splits.items():
        txt_path = os.path.join(args.out_dir, f"{split_name}.txt")
        jsonl_path = os.path.join(args.out_dir, f"{split_name}.jsonl")

        domain_counts = {}
        total_chars = 0

        with open(txt_path, "w", encoding="utf-8") as f_txt, \
             open(jsonl_path, "w", encoding="utf-8") as f_jsonl:
            for item in split_items:
                f_txt.write(item["text"] + "\n\n")
                f_jsonl.write(json.dumps(item, ensure_ascii=False) + "\n")
                dom = item["domain"]
                domain_counts[dom] = domain_counts.get(dom, 0) + 1
                total_chars += item["length_chars"]

        approx_tokens = total_chars // 4
        manifest["splits"][split_name] = {
            "samples": len(split_items),
            "domains": domain_counts,
            "total_chars": total_chars,
            "approx_tokens": approx_tokens,
            "txt_file": txt_path,
            "jsonl_file": jsonl_path
        }
        print(f"\n[builder] Saved {split_name.upper()} split:")
        print(f"  -> File: {txt_path} ({total_chars} chars, ~{approx_tokens} tokens)")
        print(f"  -> Breakdown: {domain_counts}")

    # Save manifest
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[builder] Dataset manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
