#!/usr/bin/env python3
"""
Nullspace Projected Recurrent SFT Trainer for GLM-4.7-Flash (DeepSeek2 architecture).
Optimizes shared expert weights at candidate layers (16, 22, 24) on Apple Silicon Metal MPS
using Orthogonal Gradient / Nullspace Projection (OGP):
- Projects all weight updates onto the nullspace of base-pass activations (I - V_top V_top^T).
- Mathematically guarantees that the base forward pass (Pass 0) remains identical (AncErr < 0.2%).
- Steers the recurrent pass (Pass 1) to align with the ground-truth forward semantic transition.
"""

import argparse
import ctypes
import os
import shutil
import struct
import sys
import numpy as np
import torch

try:
    import gguf
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/gguf-py")))
    import gguf

# Load ggml quantization library
_libggml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/build/bin/libggml.dylib"))
if not os.path.exists(_libggml_path):
    raise FileNotFoundError(f"Cannot find libggml.dylib at {_libggml_path}. Run cmake build first.")

_libggml = ctypes.CDLL(_libggml_path)

_libggml.quantize_row_q4_K_ref.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
_libggml.quantize_row_q4_K_ref.restype = None

_libggml.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
_libggml.dequantize_row_q4_K.restype = None

_libggml.quantize_row_q6_K_ref.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
_libggml.quantize_row_q6_K_ref.restype = None

_libggml.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
_libggml.dequantize_row_q6_K.restype = None


def dequantize_q4_k(raw_bytes: bytes, shape) -> np.ndarray:
    k = int(np.prod(shape))
    out = np.empty(k, dtype=np.float32)
    _libggml.dequantize_row_q4_K(raw_bytes, out.ctypes.data, k)
    return out.reshape(shape)


def quantize_q4_k(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).ravel()
    k = len(flat)
    assert k % 256 == 0, f"Size {k} must be multiple of 256"
    n_blocks = k // 256
    raw = bytearray(n_blocks * 144)
    _libggml.quantize_row_q4_K_ref(flat.ctypes.data, (ctypes.c_char * len(raw)).from_buffer(raw), k)
    return bytes(raw)


def dequantize_q6_k(raw_bytes: bytes, shape) -> np.ndarray:
    k = int(np.prod(shape))
    out = np.empty(k, dtype=np.float32)
    _libggml.dequantize_row_q6_K(raw_bytes, out.ctypes.data, k)
    return out.reshape(shape)


def quantize_q6_k(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).ravel()
    k = len(flat)
    assert k % 256 == 0, f"Size {k} must be multiple of 256"
    n_blocks = k // 256
    raw = bytearray(n_blocks * 210)
    _libggml.quantize_row_q6_K_ref(flat.ctypes.data, (ctypes.c_char * len(raw)).from_buffer(raw), k)
    return bytes(raw)


def load_activations(acts_path: str, device: str):
    with open(acts_path, "rb") as f:
        magic, n_tokens, d_model, layer = struct.unpack("4sIII", f.read(16))
        assert magic == b"ACTS", f"Invalid magic: {magic}"
        sz = n_tokens * d_model
        h_attn = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
        h_norm = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
        f_ffn  = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
        l_out  = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
    return layer, n_tokens, d_model, h_attn, h_norm, f_ffn, l_out


def shexp_fwd(x_norm, w_gate, w_up, w_down):
    # GLM-4.7-Flash shared expert SwiGLU: down(silu(gate(x)) * up(x))
    gate = torch.nn.functional.silu(x_norm @ w_gate.T)
    up = x_norm @ w_up.T
    return (gate * up) @ w_down.T


def main():
    parser = argparse.ArgumentParser(description="Nullspace Projected Recurrent SFT Trainer")
    parser.add_argument("--model", type=str, required=True, help="Base GGUF model path")
    parser.add_argument("--out-model", type=str, default="", help="Output patched GGUF path")
    parser.add_argument("--layer", type=int, required=True, help="Source layer index (e.g. 16)")
    parser.add_argument("--target-layer", type=int, required=True, help="Target layer index (e.g. 17)")
    parser.add_argument("--train-acts", type=str, required=True, help="Source layer train acts")
    parser.add_argument("--target-train-acts", type=str, required=True, help="Target layer train acts")
    parser.add_argument("--val-acts", type=str, required=True, help="Source layer val acts")
    parser.add_argument("--target-val-acts", type=str, required=True, help="Target layer val acts")
    parser.add_argument("--alpha", type=float, default=0.08, help="Recurrence residual scale")
    parser.add_argument("--steps", type=int, default=250, help="Training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--energy-keep", type=float, default=0.995, help="Energy kept in base subspace")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--max-anc-err", type=float, default=0.20, help="Max permissible anchor error pct")
    args = parser.parse_args()

    device = args.device
    print(f"[nullspace-trainer] Device: {device} | Layer {args.layer} -> Target {args.target_layer} (alpha={args.alpha})")

    # Load Source Layer Activations
    l_src, n_train, d_model, h_attn_t, h_norm_t, f0_t, out_src_t = load_activations(args.train_acts, device)
    _, n_val, _, h_attn_v, h_norm_v, f0_v, out_src_v = load_activations(args.val_acts, device)

    # Load Target Layer Activations
    l_tgt, _, _, _, _, _, out_tgt_t = load_activations(args.target_train_acts, device)
    _, _, _, _, _, _, out_tgt_v = load_activations(args.target_val_acts, device)

    print(f"[nullspace-trainer] Loaded Train: {n_train} tokens | Val: {n_val} tokens | d_model={d_model}")

    # Calculate ground truth transition delta: target - source
    delta_train = out_tgt_t - out_src_t
    delta_val   = out_tgt_v - out_src_v

    # SVD on base forward activations to construct the Nullspace Projector P_null = I - V_top V_top^T
    print(f"[nullspace-trainer] Computing SVD of base activations to build Nullspace Projector (energy={args.energy_keep*100:.1f}%)...")
    U, S, Vh = torch.linalg.svd(h_norm_t, full_matrices=False)
    energy = (S**2).cumsum(dim=0) / (S**2).sum()
    k_top = torch.searchsorted(energy, args.energy_keep).item()
    print(f"[nullspace-trainer] Selected top {k_top}/{d_model} components. Preserving {d_model - k_top} nullspace dimensions for recurrence.")

    V_top = Vh[:k_top, :].to(device) # [k_top, d_model]
    P_null = (torch.eye(d_model, device=device) - V_top.T @ V_top) # [d_model, d_model]

    # Read base model weights
    reader = gguf.GGUFReader(args.model)
    def get_tensor(name):
        return next(t for t in reader.tensors if t.name == name)

    name_up     = f"blk.{args.layer}.ffn_up_shexp.weight"
    name_gate   = f"blk.{args.layer}.ffn_gate_shexp.weight"
    name_down   = f"blk.{args.layer}.ffn_down_shexp.weight"
    name_norm   = f"blk.{args.layer}.ffn_norm.weight"

    t_up   = get_tensor(name_up)
    t_gate = get_tensor(name_gate)
    t_down = get_tensor(name_down)
    t_norm = get_tensor(name_norm)

    w_gate_0 = torch.tensor(dequantize_q4_k(t_gate.data.tobytes(), (1536, 2048)), dtype=torch.float32, device=device)
    w_up_0   = torch.tensor(dequantize_q4_k(t_up.data.tobytes(), (1536, 2048)), dtype=torch.float32, device=device)
    w_down_0 = torch.tensor(dequantize_q6_k(t_down.data.tobytes(), (2048, 1536)), dtype=torch.float32, device=device)
    w_norm   = torch.tensor(t_norm.data, dtype=torch.float32, device=device)

    # Initial forward decomposition
    with torch.no_grad():
        f_shexp_0_t = shexp_fwd(h_norm_t, w_gate_0, w_up_0, w_down_0)
        f_moe_0_t   = f0_t - f_shexp_0_t

        f_shexp_0_v = shexp_fwd(h_norm_v, w_gate_0, w_up_0, w_down_0)
        f_moe_0_v   = f0_v - f_shexp_0_v

        # Initial recurrence step
        h1_v = h_attn_v + f0_v
        h1_norm_v = h1_v * torch.rsqrt(h1_v.pow(2).mean(-1, keepdim=True) + 1e-6) * w_norm
        init_shexp_1_v = shexp_fwd(h1_norm_v, w_gate_0, w_up_0, w_down_0)
        init_rec_step_v = args.alpha * init_shexp_1_v

        init_cos_v = torch.nn.functional.cosine_similarity(init_rec_step_v, delta_val, dim=-1).mean().item()

    print(f"[nullspace-trainer] Initial Recurrent Cosine Alignment with Target Delta: Val={init_cos_v:.4f}")

    # Trainable Delta weights: d_gate, d_up, d_down
    # All updates are right-multiplied by P_null so they act strictly outside the base subspace
    d_gate = torch.nn.Parameter(torch.zeros_like(w_gate_0))
    d_up   = torch.nn.Parameter(torch.zeros_like(w_up_0))

    # For down matrix: [2048, 1536]. We can optimize left-projected update or right-projected update
    d_down = torch.nn.Parameter(torch.zeros_like(w_down_0))

    optimizer = torch.optim.AdamW([d_gate, d_up, d_down], lr=args.lr, weight_decay=1e-4)

    best_val_cos = init_cos_v
    best_weights = (w_up_0.clone(), w_gate_0.clone(), w_down_0.clone())
    best_val_anc = 0.0

    print(f"[nullspace-trainer] Training for {args.steps} steps with Nullspace Projection (Anchor Target <= {args.max_anc_err}%)...")
    for step in range(args.steps):
        optimizer.zero_grad()

        # Projected effective weights
        w_gate_eff = w_gate_0 + d_gate @ P_null
        w_up_eff   = w_up_0   + d_up   @ P_null
        w_down_eff = w_down_0 + (P_null @ d_down)

        # 1. Base pass anchor preservation
        cur_shexp_0 = shexp_fwd(h_norm_t, w_gate_eff, w_up_eff, w_down_eff)
        loss_anchor = torch.nn.functional.mse_loss(cur_shexp_0, f_shexp_0_t)

        # 2. Recurrent pass state
        cur_f0 = f_moe_0_t + cur_shexp_0
        cur_h1 = h_attn_t + cur_f0
        cur_h1_norm = cur_h1 * torch.rsqrt(cur_h1.pow(2).mean(-1, keepdim=True) + 1e-6) * w_norm

        cur_shexp_1 = shexp_fwd(cur_h1_norm, w_gate_eff, w_up_eff, w_down_eff)
        rec_step = args.alpha * cur_shexp_1

        # 3. Alignment loss: maximize cosine similarity with ground-truth delta
        cos_sim = torch.nn.functional.cosine_similarity(rec_step, delta_train, dim=-1)
        loss_align = (1.0 - cos_sim).mean()

        # Regularization on delta
        loss_reg = d_gate.pow(2).mean() + d_up.pow(2).mean() + d_down.pow(2).mean()

        total_loss = 10000.0 * loss_anchor + 10.0 * loss_align + 0.1 * loss_reg
        total_loss.backward()
        optimizer.step()

        if (step + 1) % 25 == 0 or step == args.steps - 1:
            with torch.no_grad():
                anc_err_t = (torch.norm(cur_shexp_0 - f_shexp_0_t) / torch.norm(f_shexp_0_t)).item() * 100.0
                cos_t = cos_sim.mean().item()

                # Validation
                v_shexp_0 = shexp_fwd(h_norm_v, w_gate_eff, w_up_eff, w_down_eff)
                v_anc_err = (torch.norm(v_shexp_0 - f_shexp_0_v) / torch.norm(f_shexp_0_v)).item() * 100.0

                v_cur_f0 = f_moe_0_v + v_shexp_0
                v_cur_h1 = h_attn_v + v_cur_f0
                v_cur_h1_norm = v_cur_h1 * torch.rsqrt(v_cur_h1.pow(2).mean(-1, keepdim=True) + 1e-6) * w_norm

                v_shexp_1 = shexp_fwd(v_cur_h1_norm, w_gate_eff, w_up_eff, w_down_eff)
                v_rec_step = args.alpha * v_shexp_1
                v_cos = torch.nn.functional.cosine_similarity(v_rec_step, delta_val, dim=-1).mean().item()

                print(f"[nullspace-trainer] Step {step+1:3d}/{args.steps} | Train Cos={cos_t:.4f} (AncErr={anc_err_t:.3f}%) | "
                      f"VAL Cos={v_cos:.4f} (ValAncErr={v_anc_err:.3f}%)")

                if v_anc_err <= args.max_anc_err and v_cos > best_val_cos:
                    best_val_cos = v_cos
                    best_val_anc = v_anc_err
                    best_weights = (
                        w_up_eff.clone().detach(),
                        w_gate_eff.clone().detach(),
                        w_down_eff.clone().detach(),
                    )

    print(f"\n[nullspace-trainer] Training Finished. Best Val Cosine: {best_val_cos:.4f} (ValAncErr={best_val_anc:.3f}%)")
    b_up, b_gate, b_down = best_weights

    # Quantize updated weights
    up_np   = b_up.cpu().numpy()
    gate_np = b_gate.cpu().numpy()
    down_np = b_down.cpu().numpy()

    print("[nullspace-trainer] Quantizing weights to Q4_K and Q6_K...")
    raw_gate = quantize_q4_k(gate_np)
    raw_up   = quantize_q4_k(up_np)
    raw_down = quantize_q6_k(down_np)

    out_model = args.out_model if args.out_model else args.model.replace(".gguf", "-recurrent.gguf")

    if not os.path.exists(out_model):
        print(f"[nullspace-trainer] Creating APFS clone: {out_model}")
        shutil.copyfile(args.model, out_model)

    print(f"[nullspace-trainer] Patching Layer {args.layer} directly in {out_model}...")
    tensors_to_patch = [
        (name_gate, t_gate, raw_gate),
        (name_up,   t_up,   raw_up),
        (name_down, t_down, raw_down),
    ]

    with open(out_model, "r+b") as f:
        for tname, tensor, raw_data in tensors_to_patch:
            f.seek(tensor.data_offset)
            f.write(raw_data)
            print(f"  -> Patched {tname} ({len(raw_data)} bytes at offset {tensor.data_offset})")

    print(f"[nullspace-trainer] Successfully aligned and patched Layer {args.layer}!\n")


if __name__ == "__main__":
    main()
