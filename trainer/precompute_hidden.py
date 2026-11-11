#!/usr/bin/env python3
"""
Precomputes and caches hidden states h_40_in (input to layer 40) and vanilla logits/targets
across train and validation token chunks. Since layers 0..39 are completely frozen and receive
no gradients during loop training, caching h_40_in allows instant iteration during backprop.
"""

import argparse
import ast
import os
import sys
import time
import torch

sys.path.insert(0, "trainer")
from glm_torch import Layer, rms

DEV, DT = "mps", torch.bfloat16


def precompute_split(tokens_path: str, out_dir: str, split_name: str, n_chunks: int, chunk_len: int = 1024):
    os.makedirs(out_dir, exist_ok=True)
    raw = ast.literal_eval(open(tokens_path).read().strip())
    total_tokens = len(raw)
    max_chunks = total_tokens // chunk_len
    n_chunks = min(n_chunks, max_chunks)
    print(f"[{split_name}] Extracting {n_chunks} chunks x {chunk_len} tokens ({n_chunks * chunk_len} tokens total)...")

    head = torch.load("results/stage0/fp16cache/head.pt", map_location="cpu", mmap=True)
    tok_embd = head["tok_embd"]
    out_norm = head["output_norm"].to(DEV)
    W_out = head["output"].to(DEV, DT)
    pos = torch.arange(chunk_len, device=DEV)

    chunks_data = []
    for c in range(n_chunks):
        c_toks = raw[c * chunk_len : (c + 1) * chunk_len]
        c_ids = torch.tensor(c_toks, device=DEV)
        chunks_data.append((c_ids, tok_embd[c_ids.cpu()].to(DEV, DT)))

    print(f"[{split_name}] Running layers 0..39...")
    t0 = time.time()
    with torch.no_grad():
        for i in range(40):
            t_l = time.time()
            L = Layer(i, device=DEV, dtype=DT)
            for c in range(n_chunks):
                chunks_data[c] = (chunks_data[c][0], L.forward(chunks_data[c][1], pos))
            L.free()
            if (i + 1) % 10 == 0:
                print(f"  Processed layer {i}/39 ({time.time() - t_l:.1f}s/layer, total elapsed: {time.time() - t0:.1f}s)")

        # Save h_40_in for each chunk
        h40_list = [cd[1].cpu() for cd in chunks_data]

        # Also continue layers 40..46 to get exact vanilla logits & NLL baseline
        print(f"[{split_name}] Running layers 40..46 for vanilla baseline reference...")
        vanilla_states = [cd[1] for cd in chunks_data]
        for i in range(40, 47):
            L = Layer(i, device=DEV, dtype=DT)
            for c in range(n_chunks):
                vanilla_states[c] = L.forward(vanilla_states[c], pos)
            L.free()

        vanilla_logits_list = []
        nll_list = []
        half = chunk_len // 2
        for c in range(n_chunks):
            cur = vanilla_states[c]
            lg = (rms(cur, out_norm) @ W_out.T).float() # [T, V]
            # Save top 64 logits or log_probs to save space
            lp = torch.log_softmax(lg[half - 1 : chunk_len - 1], dim=-1)
            ids = chunks_data[c][0]
            loss_c = -lp.gather(-1, ids[half:chunk_len, None]).squeeze(-1)
            nll_list.append(loss_c.cpu())

            top_vals, top_idx = torch.topk(lp, k=64, dim=-1)
            vanilla_logits_list.append((top_vals.cpu(), top_idx.cpu()))

        total_nll = torch.cat(nll_list).mean().item()
        print(f"[{split_name}] Vanilla baseline PPL = {torch.exp(torch.tensor(total_nll)):.4f} (NLL = {total_nll:.4f})")

    out_file = os.path.join(out_dir, f"{split_name}_cached.pt")
    torch.save({
        "n_chunks": n_chunks,
        "chunk_len": chunk_len,
        "ids": [cd[0].cpu() for cd in chunks_data],
        "h40_in": h40_list,
        "vanilla_top_lp": vanilla_logits_list,
        "vanilla_nll": total_nll,
    }, out_file)
    print(f"[{split_name}] Successfully saved cached data to {out_file} ({os.path.getsize(out_file) / 1e6:.1f} MB)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="results/stage0/ref/train_tokens.txt")
    ap.add_argument("--val-tokens", default="results/stage0/ref/val_tokens.txt")
    ap.add_argument("--out-dir", default="results/stage0/cache_h40")
    ap.add_argument("--train-chunks", type=int, default=12, help="Number of 1024-token chunks for training (~12k tokens)")
    ap.add_argument("--val-chunks", type=int, default=4, help="Number of 1024-token chunks for validation (~4k tokens)")
    ap.add_argument("--chunk-len", type=int, default=1024)
    args = ap.parse_args()

    precompute_split(args.val_tokens, args.out_dir, "val", args.val_chunks, args.chunk_len)
    precompute_split(args.train_tokens, args.out_dir, "train", args.train_chunks, args.chunk_len)


if __name__ == "__main__":
    main()
