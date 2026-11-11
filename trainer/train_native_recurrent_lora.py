#!/usr/bin/env python3
"""
Trains a native recurrent LoRA adapter matching the exact C++ computation of llama.cpp (deepseek2.cpp)
via PyTorch autograd on LM-NLL + KL divergence to vanilla predictions.
Guarantees zero-degradation at initialization (B=0).
Exports binary in 0x4C4F4F50 format ready for llama-server.
"""

import argparse
import math
import os
import struct
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "trainer")
from glm_torch import Layer, rms

DEV, DT = "mps", torch.bfloat16


class NativeLayerRecurrentModel(nn.Module):
    def __init__(self, target_layer: int = 44, rank: int = 16, alpha: float = 0.027, scale: float = 0.1):
        super().__init__()
        self.target_layer = target_layer
        self.rank = rank
        self.alpha = alpha
        self.scale = scale

        print(f"[native_model] Pre-loading layers 40..46 onto {DEV} ({DT}) for target layer {target_layer}...")
        self.layers = [Layer(i, device=DEV, dtype=DT) for i in range(40, 47)]

        head = torch.load("results/stage0/fp16cache/head.pt", map_location="cpu", mmap=True)
        self.out_norm = head["output_norm"].to(DEV)
        self.W_out = head["output"].to(DEV, DT)

        # Recurrent LoRA matching deepseek2.cpp:
        # lora_mid = ggml_mul_mat(ctx0, lora.a, r_norm)
        # lora_out = ggml_mul_mat(ctx0, lora.b, lora_mid) * scale
        # A: [rank, 2048], B: [2048, rank]
        # B initialized to 0 => exactly 0 perturbation at start!
        self.A = nn.Parameter(torch.randn(rank, 2048, device=DEV, dtype=DT) * 0.02)
        self.B = nn.Parameter(torch.zeros(2048, rank, device=DEV, dtype=DT))

    def forward(self, h40_in, pos):
        cur = h40_in
        for i, L in enumerate(self.layers):
            layer_idx = 40 + i
            if layer_idx == self.target_layer:
                # 1. Base forward of target layer
                mid = cur + L.attn(cur, pos, rope_style="normal")
                base_ffn = L.ffn(mid, gating="sigmoid")
                h_base = mid + base_ffn

                # 2. Recurrent loop matching deepseek2.cpp lines 905-920
                r_norm = rms(h_base, L.w["ffn_norm"])
                r_ffn = L.ffn(r_norm, gating="sigmoid")
                lora_out = self.scale * ((r_norm @ self.A.T) @ self.B.T)
                cur = h_base + self.alpha * (r_ffn + lora_out)
            else:
                cur = L.forward(cur, pos)

        logits = (rms(cur, self.out_norm) @ self.W_out.T).float()
        return logits


def eval_val(model, val_data):
    model.eval()
    n_chunks = val_data["n_chunks"]
    chunk_len = val_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)

    val_nll = []
    with torch.no_grad():
        for c in range(n_chunks):
            h_in = val_data["h40_in"][c].to(DEV, DT)
            ids = val_data["ids"][c].to(DEV)
            logits = model(h_in, pos)
            lp = torch.log_softmax(logits[half - 1 : chunk_len - 1], dim=-1)
            loss_c = -lp.gather(-1, ids[half:chunk_len, None]).squeeze(-1)
            val_nll.append(loss_c.cpu())

    cur_nll = torch.cat(val_nll).mean().item()
    cur_ppl = math.exp(cur_nll)
    vanilla_nll = val_data["vanilla_nll"]
    vanilla_ppl = math.exp(vanilla_nll)
    d_ln_ppl = cur_nll - vanilla_nll
    return cur_ppl, d_ln_ppl


def export_binary(model, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    A_np = model.A.detach().cpu().float().numpy() # [rank, 2048]
    B_np = model.B.detach().cpu().float().numpy() # [2048, rank]
    d_model = 2048
    rank = model.rank
    scale = model.scale
    layer_idx = model.target_layer

    with open(out_path, "wb") as f:
        # Header: magic 0x4C4F4F50, version 1, n_layers 1
        f.write(struct.pack("III", 0x4C4F4F50, 1, 1))
        # Layer header: layer_idx, d_model, rank, scale
        f.write(struct.pack("iiif", layer_idx, d_model, rank, scale))
        # Tensor A data: n_in * rank floats (transposed for ggml layout: [d_model, rank] in C++)
        # In deepseek2.cpp: ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, rank) => shape (n_in, rank)
        f.write(A_np.tobytes())
        # Tensor B data: rank * n_in floats
        f.write(B_np.tobytes())

    sz = os.path.getsize(out_path)
    print(f"[export] Saved binary adapter to {out_path} ({sz} bytes, {sz/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=44)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.027)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--kl-weight", type=float, default=0.2)
    ap.add_argument("--cache-dir", default="results/stage0/cache_h40")
    ap.add_argument("--out-bin", default="results/stage0/lora_native_layer44.bin")
    a = ap.parse_args()

    val_data = torch.load(os.path.join(a.cache_dir, "val_cached.pt"), map_location="cpu")
    train_data = torch.load(os.path.join(a.cache_dir, "train_cached.pt"), map_location="cpu")

    model = NativeLayerRecurrentModel(target_layer=a.layer, rank=a.rank, alpha=a.alpha, scale=a.scale)

    # Initial validation
    v_ppl, d_ln = eval_val(model, val_data)
    print(f"\n--- Initial Validation (Epoch 0) ---")
    print(f"Val PPL={v_ppl:.4f} (Vanilla={math.exp(val_data['vanilla_nll']):.4f}), delta ln PPL={d_ln:+.6f}")

    optimizer = torch.optim.AdamW([model.A, model.B], lr=a.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=a.epochs * train_data["n_chunks"], eta_min=a.lr * 0.1
    )

    chunk_len = train_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)
    n_train_chunks = train_data["n_chunks"]

    best_d_ln = d_ln
    best_state = None

    print(f"\n--- Training Native Recurrent LoRA (Layer {a.layer}, {a.epochs} epochs) ---")
    for ep in range(1, a.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_train_chunks)

        for step_i, idx in enumerate(perm):
            t_s = time.time()
            h_in = train_data["h40_in"][idx].to(DEV, DT)
            ids = train_data["ids"][idx].to(DEV)
            top_lp, top_idx = train_data["vanilla_top_lp"][idx]
            top_lp, top_idx = top_lp.to(DEV), top_idx.to(DEV)

            optimizer.zero_grad()
            logits = model(h_in, pos)

            lp = torch.log_softmax(logits[half - 1 : chunk_len - 1], dim=-1)
            nll_loss = -lp.gather(-1, ids[half:chunk_len, None]).mean()

            # KL divergence against vanilla distribution
            p_vanilla = torch.exp(top_lp)
            p_vanilla = p_vanilla / p_vanilla.sum(dim=-1, keepdim=True)
            lp_loop_top = lp.gather(-1, top_idx)
            kl_loss = (p_vanilla * (top_lp - lp_loop_top)).sum(dim=-1).mean()

            loss = nll_loss + a.kl_weight * kl_loss
            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_([model.A, model.B], max_norm=1.0).item()
            optimizer.step()
            scheduler.step()

            dt_s = time.time() - t_s
            print(f"Ep {ep}/{a.epochs} Step {step_i+1}/{n_train_chunks} | Loss: {loss.item():.4f} (NLL: {nll_loss.item():.4f}, KL: {kl_loss.item():.4f}) | |g|: {grad_norm:.3f} | {dt_s:.1f}s")

        v_ppl, d_ln = eval_val(model, val_data)
        print(f"\n>>> Epoch {ep} Validation: PPL={v_ppl:.4f}, delta ln PPL={d_ln:+.6f} (elapsed: {time.time() - t_ep:.1f}s)\n")

        if d_ln <= best_d_ln:
            best_d_ln = d_ln
            best_state = (model.A.detach().clone(), model.B.detach().clone())
            export_binary(model, a.out_bin)

    if best_state is not None:
        model.A.data.copy_(best_state[0])
        model.B.data.copy_(best_state[1])
        export_binary(model, a.out_bin)
    else:
        export_binary(model, a.out_bin)

    print("\nTraining and export completed.")


if __name__ == "__main__":
    main()
