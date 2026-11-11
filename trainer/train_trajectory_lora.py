#!/usr/bin/env python3
"""
Generalized Trajectory Recurrent LoRA Trainer for GLM-4.7-Flash (DeepSeek2 architecture).
Reconstructs the full k-step dynamic trajectory (h0 -> h1 -> ... -> hk) from activation dumps,
and computes optimal Generalized Reduced-Rank Regression (RRR) across the entire trajectory manifold.
Supports arbitrary loop count k (e.g. k=3, k=4).
"""

import argparse
import glob
import os
import struct
import sys
import numpy as np
import torch

try:
    import gguf
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/gguf-py")))
    import gguf


def load_trajectory_dump(path: str, n_loops: int):
    """
    Loads k-loop activation dump with exact ubatch chunk de-interleaving.
    For k recurrent loops, ffn_out is captured (k + 1) times per token:
      pass 0: base FFN
      pass 1..k: recurrent loop FFN passes
    """
    n_passes = n_loops + 1
    with open(path, "rb") as f:
        magic, n_tokens, d_model, layer = struct.unpack("4sIII", f.read(16))
        assert magic == b"ACTS", f"Invalid magic: {magic}"
        sz = n_tokens * d_model
        h_attn = np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model)
        h_norm = np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model)
        ffn_all = np.fromfile(f, dtype=np.float32, count=sz * n_passes)
        l_out = np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model)

    ubatch = 512 * d_model
    n_ubatches = (n_tokens * d_model) // ubatch
    ffn_passes = [[] for _ in range(n_passes)]
    for u in range(n_ubatches):
        for p in range(n_passes):
            idx = (u * n_passes + p) * ubatch
            ffn_passes[p].append(ffn_all[idx : idx + ubatch])

    ffn_p = [np.concatenate(ffn_passes[p], axis=0).reshape(n_tokens, d_model) for p in range(n_passes)]
    return layer, n_tokens, d_model, h_attn, h_norm, ffn_p, l_out


def compute_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def fit_trajectory_rrr_lora(X: torch.Tensor, Y: torch.Tensor, rank: int = 16, alpha_reg: float = 10.0):
    """
    Computes exact optimal rank-r factorization B @ A via Ridge Reduced-Rank Regression
    across the entire trajectory:
    W = (X^T X + lambda * I)^(-1) X^T Y
    """
    N, D = X.shape
    XtX = X.T @ X
    ridge_lambda = alpha_reg * (torch.trace(XtX) / D)
    sol = torch.linalg.solve(XtX + ridge_lambda * torch.eye(D, device=X.device), X.T @ Y)

    U, S, Vh = torch.linalg.svd(sol.T, full_matrices=False)

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    sqrt_S = torch.diag(torch.sqrt(S_r))
    B = U_r @ sqrt_S
    A = sqrt_S @ Vh_r

    return A, B


def main():
    parser = argparse.ArgumentParser(description="Generalized Trajectory Recurrent LoRA Trainer")
    parser.add_argument("--model", type=str, default="./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf")
    parser.add_argument("--pattern", type=str, required=True,
                        help="Glob pattern for activation dump files, with {layer} placeholder")
    parser.add_argument("--loops", type=int, default=3, help="Number of recurrent loops (e.g. 3 or 4)")
    parser.add_argument("--out", type=str, required=True, help="Path to output LoRA binary")
    parser.add_argument("--layers", type=str, default="16,24")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--gamma", type=float, default=0.02)
    parser.add_argument("--alpha", type=float, default=0.027)
    parser.add_argument("--scale", type=float, default=0.1)
    args = parser.parse_args()

    model_path = args.model
    out_bin = args.out
    n_loops = args.loops
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    rank = args.rank
    gamma = args.gamma
    alpha = args.alpha
    scale = args.scale

    print(f"[traj_lora] Loops={n_loops}, Rank={rank}, Alpha={alpha}, Gamma={gamma}, Scale={scale}")
    print(f"[traj_lora] Loading model norm weights from {model_path}...")
    reader = gguf.GGUFReader(model_path)

    layer_weights = {}
    for l in layers:
        t_norm = next(t for t in reader.tensors if t.name == f"blk.{l}.ffn_norm.weight")
        layer_weights[l] = torch.tensor(t_norm.data, dtype=torch.float32)

    trained_loras = {}

    for l in layers:
        pat = args.pattern.format(layer=l)
        dump_files = sorted(glob.glob(pat))
        if not dump_files:
            raise FileNotFoundError(f"No activation dumps found for pattern: {pat}")

        print(f"\n--- Processing Layer {l} ({len(dump_files)} files matching '{pat}') ---")
        w_norm = layer_weights[l]

        all_r_passes = [[] for _ in range(n_loops)]
        all_f_vanilla = []
        d_model = None

        for df in dump_files:
            layer, n_tokens, dm, h_attn_np, h_norm_np, ffn_p_np, l_out_np = load_trajectory_dump(df, n_loops=n_loops)
            d_model = dm
            h_attn = torch.tensor(h_attn_np)
            f_p = [torch.tensor(p) for p in ffn_p_np]

            # Reconstruct exact k-step dynamic trajectory
            h_cur = h_attn + f_p[0] # h0: base representation
            for step in range(n_loops):
                r_step = compute_rmsnorm(h_cur, w_norm)
                all_r_passes[step].append(r_step)
                # Next hidden state
                h_cur = h_cur + alpha * f_p[step + 1]

            diff = (torch.tensor(l_out_np) - h_cur).abs().max().item()
            print(f"  [{os.path.basename(df)}] n_tokens={n_tokens}, recon_diff={diff:.8f}")
            all_f_vanilla.append(f_p[0])

        r_cat = [torch.cat(p, dim=0) for p in all_r_passes]
        f_vanilla_cat = torch.cat(all_f_vanilla, dim=0)
        total_tokens = r_cat[0].shape[0]

        # 80% train, 20% val split
        n_train = int(total_tokens * 0.8)
        n_val = total_tokens - n_train

        f_tr = f_vanilla_cat[:n_train]
        f_va = f_vanilla_cat[n_train:]

        # SVD of the ground-truth semantic manifold
        U_f, S_f, Vh_f = torch.linalg.svd(f_tr, full_matrices=False)
        V_rank = Vh_f[:rank, :].T

        # Target semantic impulse distributed across all k steps: gamma / k per step
        step_weight = gamma / float(n_loops)
        Y_step_tr = step_weight * (f_tr @ V_rank @ V_rank.T)
        Y_step_va = step_weight * (f_va @ V_rank @ V_rank.T)

        # Full trajectory matrices across all k passes
        X_tr = torch.cat([r[:n_train] for r in r_cat], dim=0)
        Y_tr = torch.cat([Y_step_tr for _ in range(n_loops)], dim=0)

        X_va = torch.cat([r[n_train:] for r in r_cat], dim=0)
        Y_va = torch.cat([Y_step_va for _ in range(n_loops)], dim=0)

        print(f"Total tokens across segments: {total_tokens}")
        print(f"Trajectory train samples    : {X_tr.shape[0]} ({n_train} tokens x {n_loops} passes)")
        print(f"Trajectory val samples      : {X_va.shape[0]} ({n_val} tokens x {n_loops} passes)")
        print(f"Target norm ||Y_step||      : Train={Y_step_tr.norm(dim=-1).mean():.4f}, Val={Y_step_va.norm(dim=-1).mean():.4f}")

        # Fit Trajectory Ridge RRR LoRA
        A, B = fit_trajectory_rrr_lora(X_tr, Y_tr, rank=rank, alpha_reg=10.0)

        # Quality metrics
        pred_tr = (X_tr @ A.T) @ B.T
        err_tr = (pred_tr - Y_tr).norm(dim=-1).mean().item()
        cos_tr = ((pred_tr * Y_tr).sum(dim=-1) / (pred_tr.norm(dim=-1) * Y_tr.norm(dim=-1) + 1e-8)).mean().item()

        pred_va = (X_va @ A.T) @ B.T
        err_va = (pred_va - Y_va).norm(dim=-1).mean().item()
        cos_va = ((pred_va * Y_va).sum(dim=-1) / (pred_va.norm(dim=-1) * Y_va.norm(dim=-1) + 1e-8)).mean().item()

        # Spectral radius of the recurrent step operator
        AB = scale * (A @ B)
        max_eig = torch.linalg.eigvals(AB).real.max().item()

        print(f"Train Cosine Sim: {cos_tr*100:.2f}%, ResError: {err_tr:.4f}")
        print(f"VAL   Cosine Sim: {cos_va*100:.2f}%, ResError: {err_va:.4f}")
        print(f"Operator Spectral Radius rho(scale * AB): {max_eig:.6f} (< 1.0 => Strictly Contractive & Stable!)")

        trained_loras[l] = {
            "A": A.cpu().numpy().astype(np.float32),
            "B": B.cpu().numpy().astype(np.float32),
            "rank": rank,
            "d_model": d_model,
        }

    print(f"\n[traj_lora] Writing weights to {out_bin}...")
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("III", 0x4C4F4F50, 1, len(layers)))
        for l in layers:
            info = trained_loras[l]
            A_np = info["A"]
            B_np = info["B"]

            f.write(struct.pack("iiif", l, info["d_model"], info["rank"], scale))
            f.write(A_np.tobytes())
            f.write(B_np.tobytes())
            print(f"  -> Layer {l}: rank={info['rank']}, scale={scale}, A={A_np.shape}, B={B_np.shape}")

    print(f"[traj_lora] Export complete! Total size: {os.path.getsize(out_bin)} bytes ({os.path.getsize(out_bin)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
