#!/usr/bin/env python3
"""
Extracts a diverse batch of real SWE-bench Lite instances from local HuggingFace cache
and formats them into structured Train and Validation corpora for recurrent layer calibration.

Train repositories:
- django, sympy, scikit-learn, astropy, matplotlib, pylint-dev, pytest-dev

Held-out Validation repositories (strictly unseen during training):
- psf (requests), pallets (flask/click), sphinx-doc, pydata (xarray)
"""

import os
import sys
from datasets import load_dataset


TRAIN_REPOS = {
    "django",
    "sympy",
    "scikit-learn",
    "astropy",
    "matplotlib",
    "pylint-dev",
    "pytest-dev",
}

VAL_REPOS = {
    "psf",
    "pallets",
    "sphinx-doc",
    "pydata",
    "mwaskom",
}


def build_swe_corpora(
    dataset_name: str = "princeton-nlp/swe-bench_lite_bm25_27_k",
    out_dir: str = "data",
    max_train_tasks: int = 8,
    max_val_tasks: int = 4,
    chars_per_task: int = 35000,
):
    os.makedirs(out_dir, exist_ok=True)
    print(f"[swe] Loading dataset '{dataset_name}' from local cache...")
    ds = load_dataset(dataset_name, split="test")
    print(f"[swe] Successfully loaded {len(ds)} instances.")

    train_chunks = []
    val_chunks = []
    train_count = 0
    val_count = 0

    repo_task_counts = {}

    train_repo_seen = {}
    val_repo_seen = {}

    for row in ds:
        inst_id = row.get("instance_id", "")
        repo = inst_id.split("__")[0]
        text = row.get("text", "")
        if not text:
            continue

        task_text = text[:chars_per_task]
        header = f"\n\n{'='*80}\n// SWE-BENCH INSTANCE: {inst_id} (Repo: {repo}, Chars: {len(task_text)})\n{'='*80}\n\n"
        formatted_entry = header + task_text

        # Enforce diversity: at most 2 tasks per repo in train
        if repo in TRAIN_REPOS and train_count < max_train_tasks and train_repo_seen.get(repo, 0) < 2:
            train_chunks.append(formatted_entry)
            train_count += 1
            train_repo_seen[repo] = train_repo_seen.get(repo, 0) + 1
            print(f"  [Train Task {train_count}/{max_train_tasks}] {inst_id} ({len(task_text)} chars)")
        # Enforce diversity: at most 1 task per repo in val
        elif repo in VAL_REPOS and val_count < max_val_tasks and val_repo_seen.get(repo, 0) < 1:
            val_chunks.append(formatted_entry)
            val_count += 1
            val_repo_seen[repo] = val_repo_seen.get(repo, 0) + 1
            print(f"  [Val Task   {val_count}/{max_val_tasks}] {inst_id} ({len(task_text)} chars)")

        if train_count >= max_train_tasks and val_count >= max_val_tasks:
            break

    train_path = os.path.join(out_dir, "swe_train_corpus.txt")
    val_path = os.path.join(out_dir, "swe_val_corpus.txt")

    train_content = "\n\n".join(train_chunks)
    val_content = "\n\n".join(val_chunks)

    with open(train_path, "w", encoding="utf-8") as f:
        f.write(train_content)

    with open(val_path, "w", encoding="utf-8") as f:
        f.write(val_content)

    print(f"\n[swe] Wrote SWE Train Corpus to: {train_path} ({len(train_content)} chars, ~{len(train_content)//4} tokens)")
    print(f"[swe] Wrote SWE Val Corpus   to: {val_path} ({len(val_content)} chars, ~{len(val_content)//4} tokens)")

    # Also build Unified corpora combining multi-domain + SWE-bench
    md_train = os.path.join(out_dir, "train_corpus.txt")
    md_val = os.path.join(out_dir, "val_corpus.txt")

    if os.path.exists(md_train):
        with open(md_train, "r", encoding="utf-8") as f:
            base_train = f.read()
        unified_train_path = os.path.join(out_dir, "unified_train_corpus.txt")
        with open(unified_train_path, "w", encoding="utf-8") as f:
            f.write(base_train + "\n\n" + train_content)
        print(f"[swe] Unified Train Corpus: {unified_train_path} ({os.path.getsize(unified_train_path)} bytes)")

    if os.path.exists(md_val):
        with open(md_val, "r", encoding="utf-8") as f:
            base_val = f.read()
        unified_val_path = os.path.join(out_dir, "unified_val_corpus.txt")
        with open(unified_val_path, "w", encoding="utf-8") as f:
            f.write(base_val + "\n\n" + val_content)
        print(f"[swe] Unified Val Corpus:   {unified_val_path} ({os.path.getsize(unified_val_path)} bytes)")


if __name__ == "__main__":
    build_swe_corpora()
