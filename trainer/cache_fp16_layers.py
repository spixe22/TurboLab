#!/usr/bin/env python3
"""One-time dequantization of GGUF layers to per-layer fp16 .pt caches (mmap-able)."""
import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/gguf-py")))
import gguf  # noqa: E402

MODEL = "./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf"
MAP = {"attn_norm": "attn_norm", "attn_q_a": "q_a", "attn_q_a_norm": "q_a_norm", "attn_q_b": "q_b",
       "attn_kv_a_mqa": "kv_a", "attn_kv_a_norm": "kv_a_norm", "attn_k_b": "k_b", "attn_v_b": "v_b",
       "attn_output": "o", "ffn_norm": "ffn_norm", "ffn_gate_inp": "router", "exp_probs_b": "exp_bias",
       "ffn_gate_exps": "gate_exps", "ffn_up_exps": "up_exps", "ffn_down_exps": "down_exps",
       "ffn_gate_shexp": "gate_sh", "ffn_up_shexp": "up_sh", "ffn_down_shexp": "down_sh",
       "ffn_gate": "gate", "ffn_up": "up", "ffn_down": "down"}


def deq(t):
    a = gguf.quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(a.copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="e.g. 16-24,46")
    ap.add_argument("--out", default="results/stage0/fp16cache")
    ap.add_argument("--head", action="store_true", help="also cache output.weight / output_norm")
    a = ap.parse_args()
    ids = []
    for part in a.layers.split(","):
        lo, _, hi = part.partition("-")
        ids += list(range(int(lo), int(hi or lo) + 1))
    os.makedirs(a.out, exist_ok=True)
    r = gguf.GGUFReader(MODEL)
    by = {t.name: t for t in r.tensors}
    for i in ids:
        path = os.path.join(a.out, f"blk{i}.pt")
        if os.path.exists(path):
            print("skip", path); continue
        sd = {}
        for k, v in MAP.items():
            t = by.get(f"blk.{i}.{k}.weight") or by.get(f"blk.{i}.{k}.bias")
            if t is None: continue
            x = deq(t)
            sd[v] = x if v.endswith("_norm") or v == "exp_bias" else x.half()
        torch.save(sd, path + ".tmp"); os.replace(path + ".tmp", path)
        print("cached", path, {k: tuple(v.shape) for k, v in list(sd.items())[:4]}, flush=True)
    if a.head:
        sd = {"output": deq(by["output.weight"]).half(), "output_norm": deq(by["output_norm.weight"]),
              "tok_embd": deq(by["token_embd.weight"]).half()}
        torch.save(sd, os.path.join(a.out, "head.pt")); print("cached head")


if __name__ == "__main__":
    main()
