#!/usr/bin/env python3
"""
Prepares a multi-domain long-context calibration corpus (JSONL) with planted
retrieval needles for D-LSA mapper distillation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from typing import List, Optional


NEEDLE_TEMPLATES = [
    ("CODE_ANCHOR", "/* [LSA_NEEDLE_{id}] const uint64_t MAGIC_KEY_{id} = 0x{hex_val}ULL; */"),
    ("MATH_ANCHOR", "$$ \\text{{Theorem {id}: }} \\Lambda_{{{id}}} = {hex_val} $$"),
    ("FACT_ANCHOR", "[Reference Anchor #{id}: The secret verification token for block {id} is {hex_val}.]"),
]


def build_synthetic_long_document(doc_id: int, target_chars: int = 16384, seed: int = 42) -> dict:
    rng = random.Random(seed + doc_id)
    needle_type, template = NEEDLE_TEMPLATES[doc_id % len(NEEDLE_TEMPLATES)]
    hex_val = f"{rng.randrange(16**8):08x}"
    needle = template.format(id=doc_id, hex_val=hex_val)

    filler_blocks = [
        "void process_block(float * out, const float * in, int n) { for (int i = 0; i < n; ++i) out[i] = in[i] * 0.5f; }",
        "Consider a sequence of vectors projected onto a unit hypersphere S^{d-1} under Ward minimum-variance clustering.",
        "При декодировании длинного контекста локальное окно охватывает последние N_window токенов, а старые ключи группируются в бакеты.",
    ]

    chunks: List[str] = [f"# Calibration Document {doc_id} ({needle_type})\n", needle, "\n"]
    cur_len = sum(len(c) for c in chunks)
    while cur_len < target_chars:
        block = rng.choice(filler_blocks)
        chunks.append(block + "\n")
        cur_len += len(block) + 1
        if cur_len > target_chars // 2 and needle not in chunks[-3:]:
            chunks.append(f"Recall query for anchor #{doc_id}: {needle}\n")
            cur_len += len(chunks[-1])

    return {
        "id": f"doc_{doc_id:04d}",
        "domain": needle_type.lower(),
        "needle_id": doc_id,
        "needle_value": hex_val,
        "text": "".join(chunks),
    }


def collect_from_source_dir(source_dir: pathlib.Path, target_chars: int) -> List[dict]:
    exts = {".cpp", ".h", ".c", ".py", ".md", ".rs", ".metal", ".cu", ".cuh"}
    files = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix in exts)
    docs: List[dict] = []
    buf: List[str] = []
    cur_len = 0
    doc_idx = 0

    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not text.strip():
            continue
        buf.append(f"// FILE: {f.name}\n{text}\n")
        cur_len += len(buf[-1])
        if cur_len >= target_chars:
            docs.append({
                "id": f"repo_chunk_{doc_idx:04d}",
                "domain": "code_and_docs",
                "text": "".join(buf),
            })
            doc_idx += 1
            buf = []
            cur_len = 0
    return docs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare long-context calibration corpus for D-LSA")
    parser.add_argument("--output", type=str, default="calibration_corpus.jsonl", help="Output JSONL file")
    parser.add_argument("--source-dir", type=str, default="", help="Optional directory of code/docs to pack")
    parser.add_argument("--n-synthetic", type=int, default=8, help="Number of synthetic needle documents to include")
    parser.add_argument("--target-chars", type=int, default=16384, help="Target characters per document")
    args = parser.parse_args(argv)

    docs: List[dict] = []
    if args.source_dir:
        src = pathlib.Path(args.source_dir)
        if src.exists():
            docs.extend(collect_from_source_dir(src, args.target_chars))

    for i in range(args.n_synthetic):
        docs.append(build_synthetic_long_document(i, target_chars=args.target_chars))

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} long-context calibration documents to '{out_path}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
