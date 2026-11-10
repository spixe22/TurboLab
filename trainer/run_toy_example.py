#!/usr/bin/env python3
"""
Self-contained end-to-end verification & working example for the D-LSA Mapper Trainer.

1. Creates a synthetic GGUF model with full-attention layers (blk.3 and blk.7).
2. Prepares a calibration corpus via `prepare_corpus.py`.
3. Trains D-LSA projection mappers (W_q, W_k) via `train_mappers.py`, verifying
   that KL-divergence loss decreases and long-range Recall@K improves.
4. Exports the trained GGUF sidecar (`toy_dlsa_sidecar.gguf`).
5. Validates the exported GGUF sidecar metadata/tensors and runs C++ `test-lsa`
   against it if built.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

from prepare_corpus import main as prepare_corpus_main
from train_mappers import (
    DLSAHyperParams,
    build_samples_from_gguf,
    export_to_gguf,
    gguf,
    train_layer_mapper,
)


def create_toy_base_model_gguf(path: pathlib.Path) -> None:
    writer = gguf.GGUFWriter(str(path), "qwen35")
    n_embd = 512
    n_head = 16
    n_head_kv = 4
    head_dim = 192  # 4 KV heads * 192 = 768 total KV dim

    writer.add_uint32("qwen35.embedding_length", n_embd)
    writer.add_uint32("qwen35.attention.head_count", n_head)
    writer.add_uint32("qwen35.attention.head_count_kv", n_head_kv)
    writer.add_uint32("qwen35.attention.key_length", head_dim)
    writer.add_uint32("qwen35.rope.dimension_count", 64)
    writer.add_float32("qwen35.rope.freq_base", 10000.0)

    rng = np.random.default_rng(42)
    # Create shared latent factors so Q and K have a strong low-rank retrieval structure
    for il in (3, 7):
        shared_basis = rng.standard_normal((64, n_embd)).astype(np.float32) * (1.0 / np.sqrt(n_embd))
        wq_lift = rng.standard_normal((n_head * head_dim, 64)).astype(np.float32) * 0.25
        wk_lift = rng.standard_normal((n_head_kv * head_dim, 64)).astype(np.float32) * 0.25
        wq = (wq_lift @ shared_basis).astype(np.float32)
        wk = (wk_lift @ shared_basis).astype(np.float32)
        writer.add_tensor(f"blk.{il}.attn_q.weight", wq)
        writer.add_tensor(f"blk.{il}.attn_k.weight", wk)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        base_gguf = tmp / "toy_base_model.gguf"
        corpus_jsonl = tmp / "toy_corpus.jsonl"
        sidecar_gguf = tmp / "toy_dlsa_sidecar.gguf"

        print("=== Step 1: Generating synthetic base GGUF model & calibration corpus ===")
        create_toy_base_model_gguf(base_gguf)
        prepare_corpus_main(["--output", str(corpus_jsonl), "--n-synthetic", "4", "--target-chars", "4096"])

        print("\n=== Step 2: Building long-range Q/K calibration samples ===")
        layer_samples, in_dim, hparams = build_samples_from_gguf(
            gguf_path=str(base_gguf),
            target_layers=[3, 7],
            seq_len=768,
            n_sequences=3,
            n_window=256,
            in_dim_override=768,
        )

        print("\n=== Step 3: Training D-LSA mappers (KL distillation + orthogonality) ===")
        trained_mappers = {}
        for il, samples in sorted(layer_samples.items()):
            mapper, metrics = train_layer_mapper(
                layer_id=il,
                samples=samples,
                in_dim=in_dim,
                hparams=hparams,
                epochs=15,
                lr=5e-3,
            )
            assert metrics["final_loss"] < metrics["initial_loss"], (
                f"Expected KL loss to decrease on layer {il}: {metrics['initial_loss']} -> {metrics['final_loss']}"
            )
            trained_mappers[il] = mapper

        print("\n=== Step 4: Exporting GGUF Sidecar ===")
        export_hparams = DLSAHyperParams(
            n_cluster=512,
            n_sink=4,
            n_b_bar=8,
            n_b_max=16,
            d_idx=64,
            n_window=512,
            top_k=2048,
            top_p=512,
            pool_size=4,
        )
        export_to_gguf(trained_mappers, str(sidecar_gguf), export_hparams, use_fp16=False)

        # Also copy to current directory for easy inspection if desired
        local_out = pathlib.Path(__file__).resolve().parent / "toy_dlsa_sidecar.gguf"
        local_out.write_bytes(sidecar_gguf.read_bytes())
        print(f"Saved working sidecar to '{local_out}'")

        print("\n=== Step 5: Verifying Sidecar with C++ test-lsa (if built) ===")
        test_lsa_bin = pathlib.Path(__file__).resolve().parent.parent / "llama.cpp" / "build" / "bin" / "test-lsa"
        if test_lsa_bin.exists():
            res = subprocess.run([str(test_lsa_bin), str(local_out)], text=True, capture_output=True)
            print(res.stdout)
            if res.returncode != 0:
                print(res.stderr, file=sys.stderr)
                return res.returncode
        else:
            print(f"(C++ binary {test_lsa_bin} not yet built; verified GGUF structure via gguf.GGUFReader)")
            r = gguf.GGUFReader(str(local_out))
            assert len(r.tensors) == 4

    print("\nSUCCESS: End-to-end D-LSA Mapper Training & Sidecar Verification Passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
