#!/usr/bin/env python3
"""
Precomputes entry states h_{S-1}, cached Pass-0 vanilla exit states h_E,
vanilla NLL, and top-K reference logprobs/indices for exact NLL + KL block training
using RAM-resident Q4ModelStore (two-phase streaming 0..S-1 then S..46).
"""
import argparse
import ast
import gc
import math
import os
import sys
import numpy as np
import torch

sys.path.insert(0, "trainer")
sys.path.insert(0, os.path.abspath("llama.cpp/gguf-py"))
import gguf  # noqa: E402
from glm_q4 import MODEL_PATH, Q4ModelStore, dequant_q4_k_mps, dequant_q6_k_mps, rms

DEV, DT = "mps", torch.bfloat16


def load_chunks(tokens_path: str, n_chunks: int, chunk_len: int) -> list:
    raw = ast.literal_eval(open(tokens_path).read().strip())
    max_chunks = len(raw) // chunk_len
    n_chunks = min(n_chunks, max_chunks)
    return [torch.tensor(raw[c * chunk_len : (c + 1) * chunk_len], dtype=torch.long) for c in range(n_chunks)]


def get_embeddings(ids_list: list) -> list:
    reader = gguf.GGUFReader(MODEL_PATH)
    by = {t.name: t for t in reader.tensors}
    t_emb = by["token_embd.weight"]
    out_shape = tuple(int(d) for d in reversed(t_emb.shape))
    raw_mps = torch.from_numpy(t_emb.data.view(np.uint8).copy()).to(DEV)
    if t_emb.tensor_type == gguf.GGMLQuantizationType.Q4_K:
        emb = dequant_q4_k_mps(raw_mps, out_shape, dtype=DT).cpu()
    elif t_emb.tensor_type == gguf.GGMLQuantizationType.Q6_K:
        emb = dequant_q6_k_mps(raw_mps, out_shape, dtype=DT).cpu()
    else:
        emb = torch.from_numpy(gguf.quants.dequantize(t_emb.data, t_emb.tensor_type).copy()).to(DT)
    del raw_mps
    torch.mps.empty_cache()
    return [emb[ids] for ids in ids_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="results/stage0/ref/train_tokens.txt")
    ap.add_argument("--val-tokens", default="results/stage0/ref/val_tokens.txt")
    ap.add_argument("--out-dir", default="results/stage0/cache_block_20_35")
    ap.add_argument("--win-start", type=int, default=20)
    ap.add_argument("--win-end", type=int, default=35)
    ap.add_argument("--train-chunks", type=int, default=32)
    ap.add_argument("--val-chunks", type=int, default=12)
    ap.add_argument("--chunk-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=32)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    splits = {
        "val": load_chunks(a.val_tokens, a.val_chunks, a.chunk_len),
        "train": load_chunks(a.train_tokens, a.train_chunks, a.chunk_len),
    }
    pos = torch.arange(a.chunk_len, device=DEV)
    half = a.chunk_len // 2

    # Phase 1: Embeddings + layers 0..win_start-1
    h_entry = {}
    for name, id_list in splits.items():
        h_entry[name] = get_embeddings(id_list)
        print(f"[{name}] Prepared {len(id_list)} x {a.chunk_len} embeddings")

    store_front = Q4ModelStore(0, a.win_start - 1, load_head=False, device=DEV, dtype=DT)
    with torch.no_grad():
        for name, embs in h_entry.items():
            out_list = []
            for b0 in range(0, len(embs), a.batch_size):
                cur = torch.stack(embs[b0 : b0 + a.batch_size], dim=0).to(DEV, DT)
                for il in range(a.win_start):
                    cur = store_front.layers[il].forward(cur, pos)
                for row in cur.cpu():
                    out_list.append(row)
                torch.mps.empty_cache()
            h_entry[name] = out_list
            print(f"[{name}] Finished front layers 0..{a.win_start - 1}")
    del store_front
    gc.collect()
    torch.mps.empty_cache()

    # Phase 2: Layers win_start..46 + head (cache Pass-0 h_end + top-K vanilla KL targets)
    store_back = Q4ModelStore(a.win_start, 46, load_head=True, device=DEV, dtype=DT)
    with torch.no_grad():
        w_out = store_back.get_output_weight_mps()
        for name in ("val", "train"):
            id_list = splits[name]
            h_in_list = h_entry[name]
            h_end_list = []
            top_lp_list = []
            top_idx_list = []
            nlls = []
            for b0 in range(0, len(h_in_list), a.batch_size):
                b1 = min(len(h_in_list), b0 + a.batch_size)
                cur = torch.stack(h_in_list[b0:b1], dim=0).to(DEV, DT)
                ids_b = torch.stack(id_list[b0:b1], dim=0).to(DEV)
                for il in range(a.win_start, a.win_end + 1):
                    cur = store_back.layers[il].forward(cur, pos)
                h_end_b = cur.cpu()
                for row in h_end_b:
                    h_end_list.append(row)
                for il in range(a.win_end + 1, 47):
                    cur = store_back.layers[il].forward(cur, pos)

                # Slice eval positions [half-1 .. chunk_len-2]
                h_eval = rms(cur[:, half - 1 : a.chunk_len - 1, :], store_back.output_norm)
                y_eval = ids_b[:, half:a.chunk_len]
                t_eval = h_eval.shape[1]
                b_lp = []
                b_idx = []
                for t0 in range(0, t_eval, 128):
                    t1 = min(t_eval, t0 + 128)
                    lg = (h_eval[:, t0:t1, :] @ w_out.T).float()
                    lp = torch.log_softmax(lg, dim=-1)
                    nll_slice = -lp.gather(-1, y_eval[:, t0:t1, None]).squeeze(-1)
                    nlls.append((nll_slice.sum().item(), nll_slice.numel()))
                    vals, idxs = torch.topk(lp, a.top_k, dim=-1)
                    b_lp.append(vals.half().cpu())
                    b_idx.append(idxs.int().cpu())
                lp_cat = torch.cat(b_lp, dim=1)
                idx_cat = torch.cat(b_idx, dim=1)
                for r_i in range(b1 - b0):
                    top_lp_list.append(lp_cat[r_i])
                    top_idx_list.append(idx_cat[r_i])
                torch.mps.empty_cache()

            van_nll = sum(s for s, _ in nlls) / sum(c for _, c in nlls)
            out_path = os.path.join(a.out_dir, f"{name}_cached.pt")
            torch.save({
                "n_chunks": len(id_list),
                "chunk_len": a.chunk_len,
                "win_start": a.win_start,
                "win_end": a.win_end,
                "ids": id_list,
                "h_in": h_in_list,
                "h_end_vanilla": h_end_list,
                "vanilla_top_lp": top_lp_list,
                "vanilla_top_idx": top_idx_list,
                "vanilla_nll": van_nll,
            }, out_path)
            print(f"[{name}] Vanilla NLL={van_nll:.5f} (PPL={math.exp(van_nll):.4f}) -> saved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
