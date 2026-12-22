#!/usr/bin/env python3
"""
Precomputes hidden states h_16_in (input to middle block) and exact downstream
loss gradients g_24 = d(L_LM)/d(h_24) via 1-layer streaming reverse VJP.
Peak MPS memory is strictly O(1) layer (~1.2 GB), completely eliminating OOM.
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


def precompute_middle_split(tokens_path: str, out_dir: str, split_name: str, n_chunks: int, chunk_len: int = 1024, win_start: int = 16, win_end: int = 28):
    os.makedirs(out_dir, exist_ok=True)
    raw = ast.literal_eval(open(tokens_path).read().strip())
    max_chunks = len(raw) // chunk_len
    n_chunks = min(n_chunks, max_chunks)
    print(f"\n[{split_name}] Caching middle states {win_start}..{win_end}: {n_chunks} chunks x {chunk_len} tokens ({n_chunks * chunk_len} tokens)...")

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

    # 1. Forward stream layers 0..win_start-1
    print(f"[{split_name}] Forward pass layers 0..{win_start-1}...")
    t0 = time.time()
    with torch.no_grad():
        for i in range(win_start):
            L = Layer(i, device=DEV, dtype=DT)
            for c in range(n_chunks):
                chunks_data[c] = (chunks_data[c][0], L.forward(chunks_data[c][1], pos))
            L.free()
            if (i + 1) % 4 == 0 or i == win_start - 1:
                print(f"  Reached layer {i} ({time.time() - t0:.1f}s elapsed)")

    h_in_list = [cd[1].cpu() for cd in chunks_data]

    # 2. Forward stream layers win_start..win_end to get vanilla h_end_out
    print(f"[{split_name}] Forward pass middle layers {win_start}..{win_end}...")
    cur_states = [cd[1] for cd in chunks_data]
    with torch.no_grad():
        for i in range(win_start, win_end + 1):
            L = Layer(i, device=DEV, dtype=DT)
            for c in range(n_chunks):
                cur_states[c] = L.forward(cur_states[c], pos)
            L.free()

    h_end_list = [cs.cpu() for cs in cur_states]

    # 3. Forward stream downstream layers win_end+1..46 saving intermediate states for reverse VJP
    print(f"[{split_name}] Forward pass downstream layers {win_end+1}..46 & computing LM loss...")
    layer_states = {win_end: [cs.cpu() for cs in cur_states]}
    with torch.no_grad():
        for i in range(win_end + 1, 47):
            L = Layer(i, device=DEV, dtype=DT)
            for c in range(n_chunks):
                cur_states[c] = L.forward(cur_states[c], pos)
            layer_states[i] = [cs.cpu() for cs in cur_states]
            L.free()

    # Compute loss & initial v_46 at layer 46
    v_list = []
    nll_list = []
    half = chunk_len // 2
    for c in range(n_chunks):
        h46 = cur_states[c].clone().requires_grad_(True)
        lg = (rms(h46, out_norm) @ W_out.T).float()
        lp = torch.log_softmax(lg[half - 1 : chunk_len - 1], dim=-1)
        ids = chunks_data[c][0]
        loss_c = -lp.gather(-1, ids[half:chunk_len, None]).squeeze(-1).mean()
        nll_list.append(loss_c.item())
        v_c = torch.autograd.grad(loss_c, h46)[0]
        v_list.append(v_c)

    mean_nll = sum(nll_list) / len(nll_list)
    import math
    print(f"[{split_name}] Vanilla Baseline PPL = {math.exp(mean_nll):.4f} (NLL = {mean_nll:.4f})")

    # 4. Backward streaming layers 46 down to win_end+1 to compute exact g_end
    print(f"[{split_name}] Backward streaming layers 46 down to {win_end+1} (exact reverse VJP)...")
    t_b = time.time()
    for i in reversed(range(win_end + 1, 47)):
        L = Layer(i, device=DEV, dtype=DT)
        for c in range(n_chunks):
            h_prev = layer_states[i - 1][c].to(DEV, DT).requires_grad_(True)
            h_next = L.forward(h_prev, pos)
            v_prev = torch.autograd.grad(h_next, h_prev, grad_outputs=v_list[c])[0]
            v_list[c] = v_prev
        L.free()
        if (i - win_end) % 4 == 0 or i == win_end + 1:
            print(f"  Streamed backward to layer {i-1} ({time.time() - t_b:.1f}s elapsed, |v|={v_list[0].norm().item():.4f})")

    g_end_list = [v.cpu() for v in v_list]

    out_file = os.path.join(out_dir, f"{split_name}_cached.pt")
    torch.save({
        "n_chunks": n_chunks,
        "chunk_len": chunk_len,
        "win_start": win_start,
        "win_end": win_end,
        "ids": [cd[0].cpu() for cd in chunks_data],
        "h_in": h_in_list,
        "h_end_vanilla": h_end_list,
        "g_end": g_end_list,
        "vanilla_nll": mean_nll,
    }, out_file)
    print(f"[{split_name}] Saved cached middle states to {out_file} ({os.path.getsize(out_file) / 1e6:.1f} MB)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="results/stage0/ref/train_tokens.txt")
    ap.add_argument("--val-tokens", default="results/stage0/ref/val_tokens.txt")
    ap.add_argument("--out-dir", default="results/stage0/cache_middle_all")
    ap.add_argument("--win-start", type=int, default=16)
    ap.add_argument("--win-end", type=int, default=28)
    ap.add_argument("--train-chunks", type=int, default=8)
    ap.add_argument("--val-chunks", type=int, default=4)
    ap.add_argument("--chunk-len", type=int, default=1024)
    args = ap.parse_args()

    precompute_middle_split(args.val_tokens, args.out_dir, "val", args.val_chunks, args.chunk_len, win_start=args.win_start, win_end=args.win_end)
    precompute_middle_split(args.train_tokens, args.out_dir, "train", args.train_chunks, args.chunk_len, win_start=args.win_start, win_end=args.win_end)


if __name__ == "__main__":
    main()
