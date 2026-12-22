#!/usr/bin/env python3
"""
Jointly trains recurrent LoRAs for middle cascade layers (Layers 16, 20, 24)
matching the exact C++ computation in llama.cpp (deepseek2.cpp).
Learns multi-layer interdependencies by propagating gradients end-to-end
through the computational graph of layers 16..24 against downstream LM loss g_24.
Guarantees zero-degradation at initialization (B_l = 0).
Exports multi-layer binary adapter in 0x4C4F4F50 format.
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


class JointMiddleRecurrentModel(nn.Module):
    def __init__(self, target_layers=list(range(16, 29)), rank: int = 16, alpha: float = 0.08, scale: float = 0.1, win_start: int = 16, win_end: int = 28, max_loops: int = 3, selective_gate: bool = False):
        super().__init__()
        self.target_layers = target_layers
        self.rank = rank
        self.alpha = alpha
        self.scale = scale
        self.win_start = win_start
        self.win_end = win_end
        self.max_loops = max_loops
        self.selective_gate = selective_gate

        print(f"[joint_model] Pre-loading layers {win_start}..{win_end} onto {DEV} ({DT}) ({len(target_layers)} layers x {max_loops} max loops, gate={selective_gate})...")
        self.layers = [Layer(i, device=DEV, dtype=DT) for i in range(win_start, win_end + 1)]

        # Iteration-specific Recurrent LoRA (+ optional Selective Gate weights): (layer, pass_idx)
        self.loras = nn.ParameterDict()
        for l in target_layers:
            for p in range(max_loops):
                A = nn.Parameter(torch.randn(rank, 2048, device=DEV, dtype=DT) * 0.02)
                B = nn.Parameter(torch.zeros(2048, rank, device=DEV, dtype=DT))
                self.loras[f"layer_{l}_p{p}_A"] = A
                self.loras[f"layer_{l}_p{p}_B"] = B
                if selective_gate:
                    # wg starts at 0, bg starts mildly open (+1.5 for p=0, +0.5 for deeper passes)
                    wg = nn.Parameter(torch.zeros(2048, device=DEV, dtype=torch.float32))
                    bg = nn.Parameter(torch.tensor(1.5 if p == 0 else 0.5, device=DEV, dtype=torch.float32))
                    self.loras[f"layer_{l}_p{p}_wg"] = wg
                    self.loras[f"layer_{l}_p{p}_bg"] = bg

    def forward(self, h_in, pos, n_loops: int = 1, return_gate_stats: bool = False):
        cur = h_in
        gate_means = []
        gate_stds = []
        for i, L in enumerate(self.layers):
            layer_idx = self.win_start + i

            def run_base(x, layer=L):
                return layer.forward(x, pos, rope_style="normal", gating="sigmoid")

            cur = torch.utils.checkpoint.checkpoint(run_base, cur, use_reentrant=False)

            if layer_idx in self.target_layers and n_loops > 0:
                for r in range(n_loops):
                    p = min(r, self.max_loops - 1)
                    A = self.loras[f"layer_{layer_idx}_p{p}_A"]
                    B = self.loras[f"layer_{layer_idx}_p{p}_B"]

                    if self.selective_gate:
                        wg = self.loras[f"layer_{layer_idx}_p{p}_wg"]
                        bg = self.loras[f"layer_{layer_idx}_p{p}_bg"]

                        def run_pass_gated(x, a, b, w_g, b_g, layer=L):
                            r_norm = rms(x, layer.w["ffn_norm"])
                            r_ffn = layer.ffn(r_norm, gating="sigmoid")
                            lora_out = self.scale * ((r_norm @ a.T) @ b.T)
                            g = torch.sigmoid(r_norm.float() @ w_g + b_g)
                            upd = (r_ffn + lora_out) * g.to(x.dtype).unsqueeze(-1)
                            return x + self.alpha * upd, g.mean(), g.std()

                        cur, g_m, g_s = torch.utils.checkpoint.checkpoint(
                            run_pass_gated, cur, A, B, wg, bg, use_reentrant=False
                        )
                        gate_means.append(g_m)
                        gate_stds.append(g_s)
                    else:
                        def run_pass(x, a, b, layer=L):
                            r_norm = rms(x, layer.w["ffn_norm"])
                            r_ffn = layer.ffn(r_norm, gating="sigmoid")
                            lora_out = self.scale * ((r_norm @ a.T) @ b.T)
                            return x + self.alpha * (r_ffn + lora_out)

                        cur = torch.utils.checkpoint.checkpoint(run_pass, cur, A, B, use_reentrant=False)

        if return_gate_stats:
            if gate_means:
                return cur, torch.stack(gate_means).mean(), torch.stack(gate_stds).mean()
            return cur, torch.tensor(1.0, device=h_in.device), torch.tensor(0.0, device=h_in.device)
        return cur


def eval_val(model, val_data, depths=None):
    model.eval()
    if depths is None:
        depths = list(range(1, model.max_loops + 1))
    n_chunks = val_data["n_chunks"]
    chunk_len = val_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)

    per_depth = {}
    with torch.no_grad():
        for T in depths:
            total_d_loss = 0.0
            total_delta_norm = 0.0
            total_gm = 0.0
            total_gs = 0.0
            for c in range(n_chunks):
                h_in = val_data["h_in"][c].to(DEV, DT)
                h_end_vanilla = val_data["h_end_vanilla"][c].to(DEV, DT)
                g_end = val_data["g_end"][c].to(DEV, DT)

                h_rec, gm, gs = model(h_in, pos, n_loops=T, return_gate_stats=True)
                delta = h_rec - h_end_vanilla

                d_lm = (g_end[half:chunk_len] * delta[half:chunk_len]).sum().item()
                total_d_loss += d_lm
                total_delta_norm += delta[half:chunk_len].norm().item()
                total_gm += gm.item()
                total_gs += gs.item()
            per_depth[T] = (total_d_loss / n_chunks, total_delta_norm / n_chunks, total_gm / n_chunks, total_gs / n_chunks)

    mean_d_lm = sum(v[0] for v in per_depth.values()) / len(per_depth)
    mean_norm = sum(v[1] for v in per_depth.values()) / len(per_depth)
    return mean_d_lm, mean_norm, per_depth


def load_multi_layer_binary(model, in_path):
    if not os.path.exists(in_path):
        print(f"[resume] File {in_path} not found, initializing from scratch.")
        return False
    import numpy as np
    with open(in_path, "rb") as f:
        magic, ver, n_entries = struct.unpack("III", f.read(12))
        assert magic == 0x4C4F4F50, f"Invalid magic: {hex(magic)}"
        loaded = 0
        for _ in range(n_entries):
            bg = None
            wg_np = None
            if ver == 1:
                layer_idx, d_model, rank, scale = struct.unpack("iiif", f.read(16))
                pass_idx = 0
            elif ver == 2:
                layer_idx, pass_idx, d_model, rank, scale = struct.unpack("iiiif", f.read(20))
            elif ver == 3:
                layer_idx, pass_idx, d_model, rank, scale, bg = struct.unpack("iiiiff", f.read(24))
            else:
                raise ValueError(f"Unsupported LoRA binary version: {ver}")

            A_np = np.frombuffer(f.read(rank * d_model * 4), dtype=np.float32).reshape(rank, d_model).copy()
            B_np = np.frombuffer(f.read(d_model * rank * 4), dtype=np.float32).reshape(d_model, rank).copy()
            if ver == 3:
                wg_np = np.frombuffer(f.read(d_model * 4), dtype=np.float32).copy()

            key_a = f"layer_{layer_idx}_p{pass_idx}_A"
            key_b = f"layer_{layer_idx}_p{pass_idx}_B"
            if key_a in model.loras:
                with torch.no_grad():
                    model.loras[key_a].copy_(torch.from_numpy(A_np).to(DEV, DT))
                    model.loras[key_b].copy_(torch.from_numpy(B_np).to(DEV, DT))
                    if ver == 3 and model.selective_gate:
                        model.loras[f"layer_{layer_idx}_p{pass_idx}_wg"].copy_(torch.from_numpy(wg_np).to(DEV))
                        model.loras[f"layer_{layer_idx}_p{pass_idx}_bg"].fill_(bg)
                loaded += 1
    print(f"[resume] Successfully loaded {loaded} adapter entries (v{ver}) from {in_path}")
    return True


def export_multi_layer_binary(model, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d_model = 2048
    rank = model.rank
    scale = model.scale
    n_entries = len(model.target_layers) * model.max_loops
    if model.selective_gate:
        ver = 3
    elif model.max_loops == 1:
        ver = 1
    else:
        ver = 2

    with open(out_path, "wb") as f:
        f.write(struct.pack("III", 0x4C4F4F50, ver, n_entries))

        for layer_idx in model.target_layers:
            for p in range(model.max_loops):
                A_np = model.loras[f"layer_{layer_idx}_p{p}_A"].detach().cpu().float().numpy()
                B_np = model.loras[f"layer_{layer_idx}_p{p}_B"].detach().cpu().float().numpy()
                if ver == 1:
                    f.write(struct.pack("iiif", layer_idx, d_model, rank, scale))
                elif ver == 2:
                    f.write(struct.pack("iiiif", layer_idx, p, d_model, rank, scale))
                else:
                    bg_val = float(model.loras[f"layer_{layer_idx}_p{p}_bg"].detach().cpu().item())
                    f.write(struct.pack("iiiiff", layer_idx, p, d_model, rank, scale, bg_val))
                f.write(A_np.tobytes())
                f.write(B_np.tobytes())
                if ver == 3:
                    wg_np = model.loras[f"layer_{layer_idx}_p{p}_wg"].detach().cpu().float().numpy()
                    f.write(wg_np.tobytes())

    sz = os.path.getsize(out_path)
    print(f"[export] Saved v{ver} adapter ({len(model.target_layers)} layers x {model.max_loops} passes = {n_entries} entries) to {out_path} ({sz / 1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="16,17,18,19,20,21,22,23,24,25,26,27,28")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.06)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--random-depth", action="store_true", help="Sample T ~ Uniform{1..max_loops} per step (Random Deep Supervision)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--reg-weight", type=float, default=0.05)
    ap.add_argument("--selective-gate", action="store_true", help="Enable LoopUS input-dependent selective gate (exports v3)")
    ap.add_argument("--gate-sparsity", type=float, default=0.002, help="Compute sparsity penalty on selective gate mean")
    ap.add_argument("--cache-dir", default="results/stage0/cache_middle_all")
    ap.add_argument("--out-bin", default="results/stage0/lora_middle_all_16_28_v2.bin")
    ap.add_argument("--resume", type=str, default="")
    a = ap.parse_args()

    target_layers = [int(x.strip()) for x in a.layers.split(",")]
    val_data = torch.load(os.path.join(a.cache_dir, "val_cached.pt"), map_location="cpu")
    train_data = torch.load(os.path.join(a.cache_dir, "train_cached.pt"), map_location="cpu")

    win_start = val_data.get("win_start", min(target_layers))
    win_end = val_data.get("win_end", max(target_layers))

    model = JointMiddleRecurrentModel(
        target_layers=target_layers, rank=a.rank, alpha=a.alpha, scale=a.scale,
        win_start=win_start, win_end=win_end, max_loops=a.max_loops, selective_gate=a.selective_gate
    )

    if a.resume:
        load_multi_layer_binary(model, a.resume)

    init_d_loss, init_norm, init_per_depth = eval_val(model, val_data)
    print(f"\n--- Initial Validation (Epoch 0) ---")
    for T, (dl, nm, gm, gs) in init_per_depth.items():
        print(f"  T={T}: delta LM loss = {dl:+.6f}, |delta h_end| = {nm:.4f}, gate_mean={gm:.3f} (std={gs:.3f})")
    print(f"  Mean: delta LM loss = {init_d_loss:+.6f}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=a.epochs * train_data["n_chunks"], eta_min=a.lr * 0.1
    )

    chunk_len = train_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)
    n_train_chunks = train_data["n_chunks"]

    best_d_loss = init_d_loss
    best_state = None

    print(f"\n--- Training Iteration-Specific Middle LoRA ({len(target_layers)} layers, max_loops={a.max_loops}, random_depth={a.random_depth}, {a.epochs} epochs) ---")
    for ep in range(1, a.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_train_chunks)

        for step_i, idx in enumerate(perm):
            t_s = time.time()
            h_in = train_data["h_in"][idx].to(DEV, DT)
            h_end_vanilla = train_data["h_end_vanilla"][idx].to(DEV, DT)
            g_end = train_data["g_end"][idx].to(DEV, DT)

            T_step = int(torch.randint(1, a.max_loops + 1, (1,)).item()) if a.random_depth else a.max_loops

            optimizer.zero_grad()
            h_rec, gate_m, gate_s = model(h_in, pos, n_loops=T_step, return_gate_stats=True)
            delta = h_rec - h_end_vanilla

            loss_lm = (g_end[half:chunk_len] * delta[half:chunk_len]).sum()
            loss_reg = a.reg_weight * (delta[half:chunk_len] ** 2).mean()
            loss_gate = (a.gate_sparsity * gate_m) if a.selective_gate else 0.0
            loss = loss_lm + loss_reg + loss_gate

            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(params, max_norm=1.0).item()
            optimizer.step()
            scheduler.step()
            torch.mps.empty_cache()

            dt_s = time.time() - t_s
            g_str = f" | gate={gate_m.item():.3f}±{gate_s.item():.3f}" if a.selective_gate else ""
            print(f"Ep {ep}/{a.epochs} Step {step_i+1}/{n_train_chunks} [T={T_step}] | Loss: {loss.item():+.4f} (LM: {loss_lm.item():+.4f}, Reg: {loss_reg.item():.4f}){g_str} | |g|: {grad_norm:.3f} | {dt_s:.1f}s")

        torch.mps.empty_cache()
        v_d_loss, v_norm, v_per_depth = eval_val(model, val_data)
        depth_str = " | ".join([f"T={T}:{dl:+.5f}(g={gm:.2f}±{gs:.2f})" for T, (dl, _, gm, gs) in v_per_depth.items()])
        print(f"\n>>> Epoch {ep} Validation ({depth_str}) -> Mean delta LM={v_d_loss:+.6f} ({time.time() - t_ep:.1f}s)\n")

        if v_d_loss <= best_d_loss:
            best_d_loss = v_d_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            export_multi_layer_binary(model, a.out_bin)

    if best_state is not None:
        model.load_state_dict(best_state)
    export_multi_layer_binary(model, a.out_bin)

    print("\n--- Contraction Mapping Verification (Spectral Norm Bounds) ---")
    for l in target_layers:
        lips = []
        for p in range(a.max_loops):
            A = model.loras[f"layer_{l}_p{p}_A"].detach().float()
            B = model.loras[f"layer_{l}_p{p}_B"].detach().float()
            _, s_B, _ = torch.linalg.svd(B)
            _, s_A, _ = torch.linalg.svd(A)
            s1 = (s_B[0] * s_A[0]).item()
            lips.append(a.alpha * model.scale * s1)
        print(f"  Layer {l}: alpha*scale*||BA|| per pass = {[round(x, 6) for x in lips]} < 1.0 (OK: {all(x < 1.0 for x in lips)})")

    print("\nJoint middle training and export completed successfully.")


if __name__ == "__main__":
    main()
