#!/usr/bin/env python3
"""
Recurrent LoRA Trainer for GLM-4.7-Flash (DeepSeek2 architecture).
Computes exact closed-form Generalized Reduced-Rank Regression (RRR) on activation manifolds
for middle layers (16, 22, 24) and exports binary weights for llama.cpp.
"""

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


def load_activations(acts_path: str):
    with open(acts_path, "rb") as f:
        magic, n_tokens, d_model, layer = struct.unpack("4sIII", f.read(16))
        assert magic == b"ACTS", f"Invalid magic: {magic}"
        sz = n_tokens * d_model
        h_attn = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model))
        h_norm = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model))
        f_ffn  = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model))
        l_out  = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model))
    return layer, n_tokens, d_model, h_attn, h_norm, f_ffn, l_out


def compute_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def fit_generalized_rrr_lora(X: torch.Tensor, Y: torch.Tensor, rank: int = 16, alpha_reg: float = 10.0):
    """
    Computes exact closed-form optimal rank-r factorization B @ A via Ridge Reduced-Rank Regression:
    W = (X^T X + lambda * I)^(-1) X^T Y
    Since pred = (X @ A.T) @ B.T = X @ (B @ A).T, we factorize sol.T into B @ A.
    A: [rank, d_model]
    B: [d_model, rank]
    """
    N, D = X.shape
    XtX = X.T @ X
    ridge_lambda = alpha_reg * (torch.trace(XtX) / D)
    sol = torch.linalg.solve(XtX + ridge_lambda * torch.eye(D, device=X.device), X.T @ Y) # [D, D]

    U, S, Vh = torch.linalg.svd(sol.T, full_matrices=False)

    U_r = U[:, :rank]           # [D, rank]
    S_r = S[:rank]              # [rank]
    Vh_r = Vh[:rank, :]         # [rank, D]

    sqrt_S = torch.diag(torch.sqrt(S_r))
    B = U_r @ sqrt_S            # [D, rank]
    A = sqrt_S @ Vh_r           # [rank, D]

    return A, B


def main():
    model_path = "./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-recurrent.gguf"
    out_bin = "results/stage0/recurrent_lora_python_16_22_24_ortho.bin"
    layers = [16, 22, 24]
    rank = 16
    gamma = 0.02 # calibrated gentle guidance on top of recurrence

    print(f"[recurrent_lora] Loading model norm weights from {model_path}...")
    reader = gguf.GGUFReader(model_path)

    layer_weights = {}
    for l in layers:
        t_norm = next(t for t in reader.tensors if t.name == f"blk.{l}.ffn_norm.weight")
        layer_weights[l] = torch.tensor(t_norm.data, dtype=torch.float32)

    trained_loras = {}

    for l in layers:
        if l == 22 and os.path.exists("results/stage0/py_acts_conditioned_l16_l22.bin"):
            # Specialized orthogonal filter: conditioned on layer 16 loop
            print(f"\n--- Layer 22 (Conditioned Orthogonal Filter) ---")
            _, n_tokens, d_model, _, _, _, l_out_cond = load_activations("results/stage0/py_acts_conditioned_l16_l22.bin")
            _, _, _, _, _, f_van, _ = load_activations("results/stage0/py_acts_layer22.bin")
            
            w_norm = layer_weights[l]
            r_norm = compute_rmsnorm(l_out_cond, w_norm)
            
            n_train = 3000
            r_tr, r_va = r_norm[:n_train], r_norm[n_train:]
            f_tr, f_va = f_van[:n_train], f_van[n_train:]
            
            # Canonical subspace from vanilla Python tokens
            U_f, S_f, Vh_f = torch.linalg.svd(f_tr, full_matrices=False)
            V16 = Vh_f[:rank, :].T
            
            Y_tr = gamma * (f_tr @ V16 @ V16.T)
            Y_va = gamma * (f_va @ V16 @ V16.T)
        else:
            acts_path = f"results/stage0/py_acts_layer{l}.bin"
            _, n_tokens, d_model, _, h_norm, f_ffn, l_out = load_activations(acts_path)
            w_norm = layer_weights[l]

            # Recurrent input on pass 1 is RMSNorm of l_out
            r_norm = compute_rmsnorm(l_out, w_norm)

            # Train / val split (3000 / 1096)
            n_train = 3000
            r_tr, r_va = r_norm[:n_train], r_norm[n_train:]
            f_tr, f_va = f_ffn[:n_train], f_ffn[n_train:]

            # SVD of true Python FFN activations
            U_f, S_f, Vh_f = torch.linalg.svd(f_tr, full_matrices=False)
            V16 = Vh_f[:rank, :].T # [D, rank]

            # Semantic subspace target: projection of f_ffn onto top-16 subspace, scaled by gamma
            Y_tr = gamma * (f_tr @ V16 @ V16.T)
            Y_va = gamma * (f_va @ V16 @ V16.T)

            print(f"\n--- Layer {l} ---")

        print(f"Train samples: {n_train}, Val samples: {n_tokens - n_train}, d_model={d_model}")
        print(f"Target norm ||Y||: Train={Y_tr.norm(dim=-1).mean():.4f}, Val={Y_va.norm(dim=-1).mean():.4f}")

        # Fit Generalized Reduced Rank LoRA on r_norm
        A, B = fit_generalized_rrr_lora(r_tr, Y_tr, rank=rank, alpha_reg=10.0)

        # Evaluate on Train
        pred_tr = (r_tr @ A.T) @ B.T
        err_tr = (pred_tr - Y_tr).norm(dim=-1).mean().item()
        cos_tr = (pred_tr * Y_tr).sum(dim=-1) / (pred_tr.norm(dim=-1) * Y_tr.norm(dim=-1) + 1e-8)
        cos_tr = cos_tr.mean().item()

        # Evaluate on Validation
        pred_va = (r_va @ A.T) @ B.T
        err_va = (pred_va - Y_va).norm(dim=-1).mean().item()
        cos_va = (pred_va * Y_va).sum(dim=-1) / (pred_va.norm(dim=-1) * Y_va.norm(dim=-1) + 1e-8)
        cos_va = cos_va.mean().item()

        print(f"Train: Residual Error={err_tr:.4f}, Cosine Sim={cos_tr*100:.2f}%, PredNorm={pred_tr.norm(dim=-1).mean().item():.4f}")
        print(f"VAL  : Residual Error={err_va:.4f}, Cosine Sim={cos_va*100:.2f}%, PredNorm={pred_va.norm(dim=-1).mean().item():.4f}")

        trained_loras[l] = {
            "A": A.cpu().numpy().astype(np.float32), # [rank, D]
            "B": B.cpu().numpy().astype(np.float32), # [D, rank]
            "rank": rank,
            "d_model": d_model,
        }

    print(f"\n[recurrent_lora] Writing weights to {out_bin}...")
    with open(out_bin, "wb") as f:
        f.write(struct.pack("III", 0x4C4F4F50, 1, len(layers)))
        for l in layers:
            info = trained_loras[l]
            A_np = info["A"] # shape [16, 2048]
            B_np = info["B"] # shape [2048, 16]
            scale = 0.1 # calibrated 0.1 scale for fine-grained guidance

            f.write(struct.pack("iiif", l, info["d_model"], info["rank"], scale))
            f.write(A_np.tobytes())
            f.write(B_np.tobytes())
            print(f"  -> Layer {l}: A shape={A_np.shape}, B shape={B_np.shape} ({A_np.nbytes + B_np.nbytes} bytes)")

    print(f"[recurrent_lora] Export complete! Total file size: {os.path.getsize(out_bin)} bytes (~{os.path.getsize(out_bin)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
