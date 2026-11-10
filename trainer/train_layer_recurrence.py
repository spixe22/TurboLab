#!/usr/bin/env python3
"""
Layerwise Recurrence Full-Weight Trainer & Fixed-Point Surgery for Qwen3.6-35B-A3B.
Optimizes layer parameters (Shared Expert + Router Gating + Norms) directly in GGUF
so that recurrent passes form a contractive mapping and error does not multiply.
"""

import argparse
import os
import shutil
import struct
import sys
import numpy as np
import torch

try:
    import gguf
except ImportError:
    # Add llama.cpp/gguf-py to path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/gguf-py")))
    import gguf


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 2D array [rows, cols] into GGML Q8_0 format."""
    flat = arr.reshape(-1, 32).astype(np.float32)
    amax = np.max(np.abs(flat), axis=1)
    d = (amax / 127.0).astype(np.float16)
    id_scale = np.where(d != 0, 127.0 / np.maximum(amax, 1e-12), 0.0)
    qs = np.clip(np.round(flat * id_scale[:, None]), -128, 127).astype(np.int8)

    dt = np.dtype([("d", np.float16), ("qs", np.int8, 32)])
    out = np.empty(len(flat), dtype=dt)
    out["d"] = d
    out["qs"] = qs
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape) -> np.ndarray:
    """Dequantize GGML Q8_0 bytes into float32 numpy array."""
    dt = np.dtype([("d", np.float16), ("qs", np.int8, 32)])
    blocks = np.frombuffer(raw, dtype=dt)
    return (blocks["qs"].astype(np.float32) * blocks["d"][:, None].astype(np.float32)).reshape(shape)


def load_activations(acts_path: str, device: str):
    with open(acts_path, "rb") as f:
        magic, n_tokens, d_model, layer = struct.unpack("4sIII", f.read(16))
        assert magic == b"ACTS", f"Invalid magic: {magic}"
        sz = n_tokens * d_model
        h_attn = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
        h_norm = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz).reshape(n_tokens, d_model), device=device)
        f_both = torch.tensor(np.fromfile(f, dtype=np.float32, count=sz * 2).reshape(2, n_tokens, d_model), device=device)
        f0 = f_both[0]
        f1 = f_both[1]
    return layer, n_tokens, d_model, h_attn, h_norm, f0, f1


def shexp_fwd(x_norm, w_gate, w_up, w_down, w_sgate):
    gate = torch.nn.functional.silu(x_norm @ w_gate.T)
    up = x_norm @ w_up.T
    down = (gate * up) @ w_down.T
    sgate = torch.sigmoid(x_norm @ w_sgate)
    return sgate[:, None] * down


def main():
    parser = argparse.ArgumentParser(description="Layerwise Recurrence Direct Weight Training")
    parser.add_argument("--model", type=str, required=True, help="Base GGUF model path")
    parser.add_argument("--out-model", type=str, default="", help="Output patched GGUF path")
    parser.add_argument("--acts", type=str, required=True, help="Path to dumped activations binary")
    parser.add_argument("--layer", type=int, default=10, help="Layer index")
    parser.add_argument("--steps", type=int, default=250, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--damping", type=float, default=0.20, help="Target contraction factor for f1")
    parser.add_argument("--train-router", action="store_true", help="Also train the router gating matrix ffn_gate_inp")
    args = parser.parse_args()

    device = args.device
    print(f"[trainer] Using device: {device}")

    layer, n_tokens, d_model, h_attn, h_norm, f0, f1 = load_activations(args.acts, device)
    print(f"[trainer] Loaded {n_tokens} tokens for Layer {layer} (d_model={d_model})")

    reader = gguf.GGUFReader(args.model)
    def get_tensor(name):
        return next(t for t in reader.tensors if t.name == name)

    name_up     = f"blk.{layer}.ffn_up_shexp.weight"
    name_gate   = f"blk.{layer}.ffn_gate_shexp.weight"
    name_down   = f"blk.{layer}.ffn_down_shexp.weight"
    name_sgate  = f"blk.{layer}.ffn_gate_inp_shexp.weight"
    name_norm   = f"blk.{layer}.post_attention_norm.weight"
    name_router = f"blk.{layer}.ffn_gate_inp.weight"

    t_up     = get_tensor(name_up)
    t_gate   = get_tensor(name_gate)
    t_down   = get_tensor(name_down)
    t_sgate  = get_tensor(name_sgate)
    t_norm   = get_tensor(name_norm)
    t_router = get_tensor(name_router)

    w_up_0     = torch.tensor(dequantize_q8_0(t_up.data, (512, 2048)), dtype=torch.float32, device=device)
    w_gate_0   = torch.tensor(dequantize_q8_0(t_gate.data, (512, 2048)), dtype=torch.float32, device=device)
    w_down_0   = torch.tensor(dequantize_q8_0(t_down.data, (2048, 512)), dtype=torch.float32, device=device)
    w_sgate_0  = torch.tensor(t_sgate.data, dtype=torch.float32, device=device)
    w_norm     = torch.tensor(t_norm.data, dtype=torch.float32, device=device)
    w_router_0 = torch.tensor(t_router.data.reshape(256, 2048), dtype=torch.float32, device=device)

    # Initial decomposition
    with torch.no_grad():
        f_shexp_0 = shexp_fwd(h_norm, w_gate_0, w_up_0, w_down_0, w_sgate_0)
        f_moe_0 = f0 - f_shexp_0

        h1 = h_attn + f0
        var1 = h1.pow(2).mean(-1, keepdim=True)
        h1_norm = h1 * torch.rsqrt(var1 + 1e-6) * w_norm
        f_shexp_1 = shexp_fwd(h1_norm, w_gate_0, w_up_0, w_down_0, w_sgate_0)
        f_moe_1 = f1 - f_shexp_1

        router_logits_0 = h_norm @ w_router_0.T
        router_logits_1 = h1_norm @ w_router_0.T

    f0_norm_val = f0.norm(dim=-1).mean().item()
    f1_norm_val = f1.norm(dim=-1).mean().item()
    print(f"[trainer] Before Surgery: ||f0||={f0_norm_val:.4f}, ||f1||={f1_norm_val:.4f} (ratio={f1_norm_val/f0_norm_val:.3f})")

    # Trainable parameters
    w_up = torch.nn.Parameter(w_up_0.clone())
    w_gate = torch.nn.Parameter(w_gate_0.clone())
    w_down = torch.nn.Parameter(w_down_0.clone())
    w_sgate = torch.nn.Parameter(w_sgate_0.clone())
    w_router = torch.nn.Parameter(w_router_0.clone()) if args.train_router else None

    params_to_opt = [w_up, w_gate, w_down, w_sgate]
    if args.train_router:
        params_to_opt.append(w_router)
        print("[trainer] Router Gate ffn_gate_inp included in optimization")

    optimizer = torch.optim.AdamW(params_to_opt, lr=args.lr, weight_decay=1e-4)

    target_f1_norm = f0_norm_val * args.damping

    print(f"[trainer] Training for {args.steps} steps with target contraction ||f1|| <= {target_f1_norm:.4f}...")
    for step in range(args.steps):
        optimizer.zero_grad()
        # Pass 0: anchor to original baseline behavior
        cur_shexp_0 = shexp_fwd(h_norm, w_gate, w_up, w_down, w_sgate)
        loss_anchor = torch.nn.functional.mse_loss(cur_shexp_0, f_shexp_0)

        # Pass 1: contractive recurrence
        cur_f0 = f_moe_0 + cur_shexp_0
        cur_h1 = h_attn + cur_f0
        var1 = cur_h1.pow(2).mean(-1, keepdim=True)
        cur_h1_norm = cur_h1 * torch.rsqrt(var1 + 1e-6) * w_norm

        cur_shexp_1 = shexp_fwd(cur_h1_norm, w_gate, w_up, w_down, w_sgate)
        cur_f1 = f_moe_1 + cur_shexp_1

        # Contraction loss: penalize ||f1|| above target
        cur_f1_norm = cur_f1.norm(dim=-1)
        loss_contract = torch.relu(cur_f1_norm - target_f1_norm).pow(2).mean() + 0.1 * cur_f1.pow(2).mean()

        # Regularization: keep close to W0
        loss_reg = (
            (w_up - w_up_0).pow(2).mean()
            + (w_gate - w_gate_0).pow(2).mean()
            + (w_down - w_down_0).pow(2).mean()
            + (w_sgate - w_sgate_0).pow(2).mean()
        )

        loss_router = 0.0
        if args.train_router:
            # Anchor router on pass 0
            cur_rlogits_0 = h_norm @ w_router.T
            loss_router_anc = torch.nn.functional.mse_loss(cur_rlogits_0, router_logits_0)
            # Damp router on pass 1
            cur_rlogits_1 = cur_h1_norm @ w_router.T
            loss_router_damp = torch.relu(cur_rlogits_1.max(dim=-1).values - 3.0).pow(2).mean()
            loss_router_reg = (w_router - w_router_0).pow(2).mean()
            loss_router = 50.0 * loss_router_anc + 1.0 * loss_router_damp + 0.01 * loss_router_reg

        total_loss = 200.0 * loss_anchor + 2.0 * loss_contract + 0.05 * loss_reg + loss_router
        total_loss.backward()
        optimizer.step()

        if (step + 1) % 50 == 0 or step == args.steps - 1:
            with torch.no_grad():
                rel_anchor = (torch.norm(cur_shexp_0 - f_shexp_0) / torch.norm(f_shexp_0)).item() * 100.0
                mean_f1 = cur_f1.norm(dim=-1).mean().item()
                print(f"[trainer] Step {step+1:3d}/{args.steps}: Loss={total_loss.item():.6f} | Anchor Err={rel_anchor:.2f}% | ||f1||={mean_f1:.4f} (ratio={mean_f1/f0_norm_val:.3f})")

    # Quantize updated weights
    up_np = w_up.detach().cpu().numpy()
    gate_np = w_gate.detach().cpu().numpy()
    down_np = w_down.detach().cpu().numpy()
    sgate_np = w_sgate.detach().cpu().numpy().astype(np.float32)

    raw_up = quantize_q8_0(up_np)
    raw_gate = quantize_q8_0(gate_np)
    raw_down = quantize_q8_0(down_np)
    raw_sgate = sgate_np.tobytes()

    assert len(raw_up) == t_up.n_bytes
    assert len(raw_gate) == t_gate.n_bytes
    assert len(raw_down) == t_down.n_bytes
    assert len(raw_sgate) == t_sgate.n_bytes

    out_model = args.out_model if args.out_model else args.model.replace(".gguf", "-recurrent.gguf")

    if not os.path.exists(out_model):
        print(f"[trainer] Creating APFS copy-on-write clone: {out_model}")
        res = os.system(f"cp -c '{args.model}' '{out_model}'")
        if res != 0:
            print("[trainer] cp -c failed, falling back to standard copy...")
            shutil.copyfile(args.model, out_model)

    # Patch weights directly at byte offsets
    print(f"[trainer] Patching layer {layer} weights in {out_model}...")
    tensors_to_patch = [
        (name_up, t_up, raw_up),
        (name_gate, t_gate, raw_gate),
        (name_down, t_down, raw_down),
        (name_sgate, t_sgate, raw_sgate),
    ]
    if args.train_router and w_router is not None:
        router_np = w_router.detach().cpu().numpy().astype(np.float32)
        raw_router = router_np.tobytes()
        assert len(raw_router) == t_router.n_bytes
        tensors_to_patch.append((name_router, t_router, raw_router))

    with open(out_model, "r+b") as f:
        for name, t_meta, raw_data in tensors_to_patch:
            f.seek(t_meta.data_offset)
            f.write(raw_data)
            print(f"  Patched {name:40s} at offset {t_meta.data_offset} ({len(raw_data)} bytes)")

    print(f"[trainer] Successfully completed Fixed-Point Weight Surgery for Layer {layer}!")
    print(f"[trainer] Patched model ready at: {out_model}")


if __name__ == "__main__":
    main()
