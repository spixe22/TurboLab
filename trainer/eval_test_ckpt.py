#!/usr/bin/env python3
"""
Evaluates trained LoopedBlock checkpoint on the held-out test split (test_tokens.txt)
measuring exact paired per-token delta NLL (= delta ln PPL) with standard errors against vanilla.
"""

import argparse
import ast
import math
import os
import sys
import torch

sys.path.insert(0, "trainer")
from glm_torch import Layer, rms

DEV, DT = "mps", torch.bfloat16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="results/stage0/ref/test_tokens.txt")
    ap.add_argument("--chunks", type=int, default=8, help="8 chunks x 2048 tokens = 16k tokens held-out")
    ap.add_argument("--n", type=int, default=2048)
    a = ap.parse_args()

    ckpt = torch.load(a.ckpt, map_location="cpu")
    print(f"Loaded checkpoint {a.ckpt}: saved d_ln_ppl={ckpt['d_ln_ppl']:+.5f}, gate={torch.tanh(ckpt['g']).item():.5f}")

    A = ckpt["A"].to(DEV, DT)
    B = ckpt["B"].to(DEV, DT)
    gate = torch.tanh(ckpt["g"]).to(DT)
    rank = A.shape[0]
    scale = 1.0 / math.sqrt(rank)

    toks = ast.literal_eval(open(a.tokens).read().strip())
    ids = [torch.tensor(toks[c * a.n : (c + 1) * a.n], device=DEV) for c in range(a.chunks)]
    head = torch.load("results/stage0/fp16cache/head.pt", map_location="cpu", mmap=True)
    pos = torch.arange(a.n, device=DEV)

    with torch.no_grad():
        xs = [head["tok_embd"][i.cpu()].to(DEV, DT) for i in ids]
        print(f"Running frozen layers 0..39 across {a.chunks} chunks...")
        for i in range(40):
            L = Layer(i)
            xs = [L.forward(x, pos) for x in xs]
            L.free()

        print("Running window [40, 45] (vanilla vs trained loop)...")
        win = [Layer(i) for i in range(40, 46)]

        vanilla_states = []
        loop_states = []

        for c, x in enumerate(xs):
            # 1. Base pass through window
            cur = x
            for L in win:
                cur = L.forward(cur, pos)
            h0 = cur
            vanilla_states.append(h0)

            # 2. Recurrent pass through window
            cur2 = h0
            for L in win:
                cur2 = L.forward(cur2, pos)
            Wh0 = cur2

            delta = scale * ((h0 @ A.T) @ B.T)
            h1 = h0 + gate * (Wh0 - h0 + delta)
            loop_states.append(h1)

        for L in win:
            L.free()

        print("Running layer 46...")
        L46 = Layer(46)
        vanilla_states = [L46.forward(h, pos) for h in vanilla_states]
        loop_states = [L46.forward(h, pos) for h in loop_states]
        L46.free()

        print("Computing held-out NLL and paired delta ln PPL...")
        out_norm = head["output_norm"].to(DEV)
        W_out = head["output"].to(DEV, DT)
        half = a.n // 2

        d_nll_all = []
        per_chunk_d_nll = []
        vanilla_nll_all = []
        loop_nll_all = []

        for c in range(a.chunks):
            # Vanilla
            lg_v = (rms(vanilla_states[c], out_norm) @ W_out.T).float()
            lp_v = torch.log_softmax(lg_v[half - 1 : a.n - 1], -1)
            nll_v = -lp_v.gather(-1, ids[c][half:, None]).squeeze(-1)

            # Looped
            lg_l = (rms(loop_states[c], out_norm) @ W_out.T).float()
            lp_l = torch.log_softmax(lg_l[half - 1 : a.n - 1], -1)
            nll_l = -lp_l.gather(-1, ids[c][half:, None]).squeeze(-1)

            d_c = nll_l - nll_v
            d_nll_all.append(d_c.cpu())
            per_chunk_d_nll.append(d_c.mean().item())
            vanilla_nll_all.append(nll_v.cpu())
            loop_nll_all.append(nll_l.cpu())

        all_d = torch.cat(d_nll_all)
        mean_d = all_d.mean().item()
        se_tok = all_d.std().item() / math.sqrt(all_d.numel())
        se_chunk = torch.tensor(per_chunk_d_nll).std().item() / math.sqrt(a.chunks)

        v_ppl = math.exp(torch.cat(vanilla_nll_all).mean().item())
        l_ppl = math.exp(torch.cat(loop_nll_all).mean().item())

        print("\n" + "=" * 60)
        print("   HELD-OUT TEST SET EVALUATION (PAIRED DELTA NLL)")
        print("=" * 60)
        print(f"Chunks evaluated   : {a.chunks} chunks x {a.n} tokens ({a.chunks * a.n} tokens)")
        print(f"Vanilla PPL        : {v_ppl:.4f}")
        print(f"Looped Model PPL   : {l_ppl:.4f}")
        print(f"Delta ln PPL       : {mean_d:+.6f}")
        print(f"SE (token-level)   : {se_tok:.6f}")
        print(f"SE (chunk-level)   : {se_chunk:.6f}")
        ci_low = mean_d - 1.96 * se_chunk
        ci_high = mean_d + 1.96 * se_chunk
        print(f"95% Conf Interval  : [{ci_low:+.6f}, {ci_high:+.6f}]")
        if ci_high < 0:
            print("Verdict            : STATISTICALLY SIGNIFICANT IMPROVEMENT (BETTER!)")
        elif ci_low > 0:
            print("Verdict            : STATISTICALLY SIGNIFICANT REGRESSION (WORSE)")
        else:
            print("Verdict            : NO SIGNIFICANT DEGRADATION (PARITY WITHIN ERROR)")
        print("=" * 60)


if __name__ == "__main__":
    main()
