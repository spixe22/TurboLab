#!/usr/bin/env python3
"""
Layerwise Recurrence Full-Weight Trainer & Fixed-Point Surgery for GLM-4.7-Flash (DeepSeek2 architecture).
Optimizes layer parameters (Shared Expert SwiGLU + Norms) directly in GGUF
so that recurrent passes form a contractive mapping and error does not multiply.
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
    parser = argparse.ArgumentParser(description="GLM-4.7-Flash Layerwise Recurrence Direct Weight Training")
    parser.add_argument("--model", type=str, required=True, help="Base GGUF model path")
    parser.add_argument("--out-model", type=str, default="", help="Output patched GGUF path")
    parser.add_argument("--train-acts", type=str, required=True, help="Path to train activations binary")
    parser.add_argument("--val-acts", type=str, default="", help="Path to val activations binary")
    parser.add_argument("--layer", type=int, default=42, help="Layer index")
    parser.add_argument("--steps", type=int, default=300, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--damping", type=float, default=0.20, help="Target contraction factor for recurrent pass")
    args = parser.parse_args()

    device = args.device
    print(f"[trainer] Using device: {device}")

    layer, n_tokens, d_model, h_attn, h_norm, f0, _ = load_activations(args.train_acts, device)
    print(f"[trainer] Loaded TRAIN {n_tokens} tokens for Layer {layer} (d_model={d_model})")

    has_val = bool(args.val_acts and os.path.exists(args.val_acts))
    if has_val:
        _, n_val, _, h_attn_val, h_norm_val, f0_val, _ = load_activations(args.val_acts, device)
        print(f"[trainer] Loaded VAL   {n_val} tokens for Layer {layer} (d_model={d_model})")
    else:
        split_idx = int(n_tokens * 0.8)
        h_attn_val, h_norm_val, f0_val = h_attn[split_idx:], h_norm[split_idx:], f0[split_idx:]
        h_attn, h_norm, f0 = h_attn[:split_idx], h_norm[:split_idx], f0[:split_idx:]
        n_tokens = split_idx
        n_val = len(h_attn_val)
        print(f"[trainer] Split activations into TRAIN ({n_tokens} tokens) and VAL ({n_val} tokens)")

    reader = gguf.GGUFReader(args.model)
    def get_tensor(name):
        return next(t for t in reader.tensors if t.name == name)

    name_up     = f"blk.{layer}.ffn_up_shexp.weight"
    name_gate   = f"blk.{layer}.ffn_gate_shexp.weight"
    name_down   = f"blk.{layer}.ffn_down_shexp.weight"
    name_norm   = f"blk.{layer}.ffn_norm.weight"

    t_up   = get_tensor(name_up)
    t_gate = get_tensor(name_gate)
    t_down = get_tensor(name_down)
    t_norm = get_tensor(name_norm)

    # Dequantize initial shared expert weights
    # Note: GGUF shape is [cols, rows]
    # ffn_gate_shexp: shape [2048, 1536] -> matrix [1536, 2048]
    # ffn_up_shexp:   shape [2048, 1536] -> matrix [1536, 2048]
    # ffn_down_shexp: shape [1536, 2048] -> matrix [2048, 1536]
    w_gate_0 = torch.tensor(dequantize_q4_k(t_gate.data.tobytes(), (1536, 2048)), dtype=torch.float32, device=device)
    w_up_0   = torch.tensor(dequantize_q4_k(t_up.data.tobytes(), (1536, 2048)), dtype=torch.float32, device=device)
    w_down_0 = torch.tensor(dequantize_q6_k(t_down.data.tobytes(), (2048, 1536)), dtype=torch.float32, device=device)
    w_norm   = torch.tensor(t_norm.data, dtype=torch.float32, device=device)

    # Baseline decomposition
    with torch.no_grad():
        f_shexp_0 = shexp_fwd(h_norm, w_gate_0, w_up_0, w_down_0)
        f_moe_0 = f0 - f_shexp_0

        # Recurrent pass 1 state
        h1 = h_attn + f0
        var1 = h1.pow(2).mean(-1, keepdim=True)
        h1_norm = h1 * torch.rsqrt(var1 + 1e-6) * w_norm
        f_shexp_1 = shexp_fwd(h1_norm, w_gate_0, w_up_0, w_down_0)
        # Baseline total recurrent pass estimate (approximate MoE pass 1 as scaled pass 0)
        f_moe_1 = f_moe_0 * 0.95

        # Val baseline
        f_shexp_0_val = shexp_fwd(h_norm_val, w_gate_0, w_up_0, w_down_0)
        f_moe_0_val = f0_val - f_shexp_0_val

        h1_v = h_attn_val + f0_val
        var1_v = h1_v.pow(2).mean(-1, keepdim=True)
        h1_norm_val = h1_v * torch.rsqrt(var1_v + 1e-6) * w_norm
        f_shexp_1_val = shexp_fwd(h1_norm_val, w_gate_0, w_up_0, w_down_0)
        f_moe_1_val = f_moe_0_val * 0.95

    f0_norm_t = f0.norm(dim=-1).mean().item()
    f1_base_norm_t = (f_moe_1 + f_shexp_1).norm(dim=-1).mean().item()
    val_f0_base_norm = f0_val.norm(dim=-1).mean().item()
    val_f1_base_norm = (f_moe_1_val + f_shexp_1_val).norm(dim=-1).mean().item()

    print(f"[trainer] Before Surgery (TRAIN): ||f0||={f0_norm_t:.4f}, ||f1||={f1_base_norm_t:.4f} (ratio={f1_base_norm_t/f0_norm_t:.3f})")
    print(f"[trainer] Before Surgery (VAL)  : ||f0||={val_f0_base_norm:.4f}, ||f1||={val_f1_base_norm:.4f} (ratio={val_f1_base_norm/val_f0_base_norm:.3f})")

    # Parameters to optimize: SwiGLU shared expert
    w_up   = torch.nn.Parameter(w_up_0.clone())
    w_gate = torch.nn.Parameter(w_gate_0.clone())
    w_down = torch.nn.Parameter(w_down_0.clone())

    optimizer = torch.optim.AdamW([w_up, w_gate, w_down], lr=args.lr, weight_decay=1e-4)

    target_f1_norm = f0_norm_t * args.damping

    best_val_score = 999999.0
    best_weights = None

    print(f"[trainer] Training for {args.steps} steps with target contraction ||f1|| <= {target_f1_norm:.4f}...")
    for step in range(args.steps):
        optimizer.zero_grad()

        # Pass 0: anchor preservation
        cur_shexp_0 = shexp_fwd(h_norm, w_gate, w_up, w_down)
        loss_anchor = torch.nn.functional.mse_loss(cur_shexp_0, f_shexp_0)

        # Pass 1: contractive recurrence
        cur_f0 = f_moe_0 + cur_shexp_0
        cur_h1 = h_attn + cur_f0
        var1 = cur_h1.pow(2).mean(-1, keepdim=True)
        cur_h1_norm = cur_h1 * torch.rsqrt(var1 + 1e-6) * w_norm

        cur_shexp_1 = shexp_fwd(cur_h1_norm, w_gate, w_up, w_down)
        cur_f1 = f_moe_1 + cur_shexp_1

        cur_f1_norm = cur_f1.norm(dim=-1)
        loss_contract = torch.relu(cur_f1_norm - target_f1_norm).pow(2).mean() + 0.1 * cur_f1.pow(2).mean()

        loss_reg = (
            (w_up - w_up_0).pow(2).mean()
            + (w_gate - w_gate_0).pow(2).mean()
            + (w_down - w_down_0).pow(2).mean()
        )

        total_loss = 250.0 * loss_anchor + 2.5 * loss_contract + 0.05 * loss_reg
        total_loss.backward()
        optimizer.step()

        if (step + 1) % 25 == 0 or step == args.steps - 1:
            with torch.no_grad():
                rel_anchor = (torch.norm(cur_shexp_0 - f_shexp_0) / torch.norm(f_shexp_0)).item() * 100.0
                mean_f1 = cur_f1.norm(dim=-1).mean().item()

                # Validation pass
                v_shexp_0 = shexp_fwd(h_norm_val, w_gate, w_up, w_down)
                v_rel_anchor = (torch.norm(v_shexp_0 - f_shexp_0_val) / torch.norm(f_shexp_0_val)).item() * 100.0

                v_cur_f0 = f_moe_0_val + v_shexp_0
                v_cur_h1 = h_attn_val + v_cur_f0
                v_var1 = v_cur_h1.pow(2).mean(-1, keepdim=True)
                v_cur_h1_norm = v_cur_h1 * torch.rsqrt(v_var1 + 1e-6) * w_norm

                v_cur_shexp_1 = shexp_fwd(v_cur_h1_norm, w_gate, w_up, w_down)
                v_cur_f1 = f_moe_1_val + v_cur_shexp_1
                val_mean_f1 = v_cur_f1.norm(dim=-1).mean().item()
                val_ratio = val_mean_f1 / val_f0_base_norm

                val_score = val_ratio + 0.01 * (v_rel_anchor / 100.0)
                if val_score < best_val_score:
                    best_val_score = val_score
                    best_weights = (
                        w_up.clone().detach(),
                        w_gate.clone().detach(),
                        w_down.clone().detach(),
                    )

                print(f"[trainer] Step {step+1:3d}/{args.steps} | Train ||f1||/||f0||={mean_f1/f0_norm_t:.3f} (AncErr={rel_anchor:.2f}%) | "
                      f"VAL ||f1||/||f0||={val_ratio:.3f} (ValAncErr={v_rel_anchor:.2f}%)")

    # Restoring best checkpoint
    print(f"[trainer] Restoring best validated checkpoint (score={best_val_score:.4f})")
    b_up, b_gate, b_down = best_weights

    # Quantize updated weights
    up_np   = b_up.cpu().numpy()
    gate_np = b_gate.cpu().numpy()
    down_np = b_down.cpu().numpy()

    print("[trainer] Quantizing updated weights to Q4_K and Q6_K...")
    raw_gate = quantize_q4_k(gate_np)
    raw_up   = quantize_q4_k(up_np)
    raw_down = quantize_q6_k(down_np)

    assert len(raw_gate) == t_gate.n_bytes, f"Gate size mismatch: {len(raw_gate)} vs {t_gate.n_bytes}"
    assert len(raw_up)   == t_up.n_bytes,   f"Up size mismatch: {len(raw_up)} vs {t_up.n_bytes}"
    assert len(raw_down) == t_down.n_bytes, f"Down size mismatch: {len(raw_down)} vs {t_down.n_bytes}"

    out_model = args.out_model if args.out_model else args.model.replace(".gguf", "-recurrent.gguf")

    if not os.path.exists(out_model):
        print(f"[trainer] Creating APFS copy-on-write clone: {out_model}")
        res = os.system(f"cp -c '{args.model}' '{out_model}'")
        if res != 0:
            print("[trainer] cp -c failed, falling back to standard copy...")
            shutil.copyfile(args.model, out_model)

    print(f"[trainer] Patching layer {layer} weights directly in {out_model}...")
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

    print(f"[trainer] Successfully patched Layer {layer} in {out_model}!")


if __name__ == "__main__":
    main()
