#!/usr/bin/env python3
"""
Zero-training probe: does re-applying a window of FULL blocks (attn+FFN, per-iteration K/V)
change held-out NLL, and in which direction?

    h <- h + g * (W(h) - h),   repeated `extra` times after the vanilla pass W(x).

g=0 reproduces vanilla exactly. Reports paired per-token delta NLL (= delta ln PPL) with
token-level and chunk-level standard errors. Weights are streamed layer by layer; all configs
share each loaded layer.
"""
import argparse
import ast
import math
import sys
import torch

sys.path.insert(0, "trainer")
from glm_torch import Layer, rms  # noqa: E402

DEV, DT = "mps", torch.bfloat16


def run_window(layers, h, pos):
    for L in layers:
        h = L.forward(h, pos)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=int, required=True)
    ap.add_argument("--b", type=int, required=True)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--tokens", default="results/stage0/ref/test_tokens.txt")
    ap.add_argument("--configs", default="0:0,0.05:1,0.25:1,1:1,1:2,0.25:3",
                    help="comma list of g:extra_passes; first must be 0:0 (vanilla)")
    a = ap.parse_args()
    cfgs = [(float(c.split(":")[0]), int(c.split(":")[1])) for c in a.configs.split(",")]
    assert cfgs[0] == (0.0, 0)

    toks = ast.literal_eval(open(a.tokens).read().strip())
    ids = [torch.tensor(toks[c * a.n:(c + 1) * a.n], device=DEV) for c in range(a.chunks)]
    head = torch.load("results/stage0/fp16cache/head.pt", map_location="cpu", mmap=True)
    pos = torch.arange(a.n, device=DEV)

    with torch.no_grad():
        xs = [head["tok_embd"][i.cpu()].to(DEV, DT) for i in ids]
        for i in range(a.a):
            L = Layer(i); xs = [L.forward(x, pos) for x in xs]; L.free()

        win = [Layer(i) for i in range(a.a, a.b + 1)]
        states = {}                       # (cfg_idx, chunk) -> hidden
        for c, x in enumerate(xs):
            base = run_window(win, x, pos)
            for k, (g, extra) in enumerate(cfg for cfg in cfgs):
                h = base
                for _ in range(extra):
                    h = h + g * (run_window(win, h, pos) - h)
                states[(k, c)] = h
        for L in win: L.free()

        for i in range(a.b + 1, 47):
            L = Layer(i)
            for key in states: states[key] = L.forward(states[key], pos)
            L.free()

        out_norm = head["output_norm"].to(DEV)
        W_out = head["output"].to(DEV, DT)
        half = a.n // 2
        nll = {}
        for (k, c), h in states.items():
            lg = (rms(h, out_norm) @ W_out.T).float()
            lp = torch.log_softmax(lg[half - 1:a.n - 1], -1)
            nll[(k, c)] = -lp.gather(-1, ids[c][half:, None]).squeeze(-1)

    base_all = torch.cat([nll[(0, c)] for c in range(a.chunks)])
    print(f"window=[{a.a},{a.b}] chunks={a.chunks}x{a.n}  vanilla PPL={math.exp(base_all.mean().item()):.4f}")
    print(f"{'g':>6} {'extra':>5} | {'d lnPPL':>9} {'SE(tok)':>8} {'SE(chunk)':>9} | verdict")
    for k, (g, extra) in enumerate(cfgs):
        d_all = torch.cat([nll[(k, c)] - nll[(0, c)] for c in range(a.chunks)])
        per_chunk = torch.stack([(nll[(k, c)] - nll[(0, c)]).mean() for c in range(a.chunks)])
        se_t = d_all.std().item() / math.sqrt(d_all.numel())
        se_c = per_chunk.std().item() / math.sqrt(a.chunks)
        m = d_all.mean().item()
        verdict = "BETTER" if m < -2 * max(se_t, se_c) else ("WORSE" if m > 2 * max(se_t, se_c) else "n.s.")
        print(f"{g:6.2f} {extra:5d} | {m:+9.5f} {se_t:8.5f} {se_c:9.5f} | {verdict}")


if __name__ == "__main__":
    main()
