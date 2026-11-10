#!/usr/bin/env python3
"""
Recurrent D-LSA Transformer Trainer & Distiller for Qwen3.6-35B-A3B
===================================================================
Trains per-layer components directly from Qwen3.6-35B-A3B GGUF weights
using streaming layer-by-layer extraction (< 1.5 GB RAM on Apple Silicon MPS/CPU):

1. Index Projections W_q, W_k in R^{64 x 512}:
   - Cross-Covariance SVD warm start on teacher (Q, K) and context proxy (K_curr, K_past)
   - Joint InfoNCE + KL Distillation + Spherical Whitening
2. Recurrent Multi-Hop Query Refinement Matrix W_rec in R^{64 x 64}:
   - Trained on 2-hop transitive attention targets P^(2) = P_teacher @ P_teacher
   - Refines q^(1) = Norm(q^(0) + beta * W_rec * c_ctx^(0)) over Ward/pool centroids
3. Recurrent Micro-LoRA Adapters A_l in R^{r x 2048}, B_l in R^{2048 x r}:
   - Trained on the full Recurrent D-LSA + Shared-Expert FFN block to reconstruct
     dense full-attention output from sparse D-LSA attention + recurrent refinement
     while enforcing Jacobian contraction stability.

Exports:
  - models/qwen35moe_recurrent_lsa.gguf (W_q, W_k, W_rec + recurrent metadata)
  - config/recurrent_lora_35b.bin (RLOR binary for recurrent_lora_adapter in qwen35moe.cpp)
  - config/adaptive_compute_35b.json (Adaptive recurrent profile for full-attention layers)
"""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local gguf-py is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
GGUF_PY_PATH = REPO_ROOT / "llama.cpp" / "gguf-py"
if str(GGUF_PY_PATH) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_PATH))

from gguf import GGUFReader, GGUFWriter


FULL_ATTN_LAYERS_35B = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def dequantize_tensor(raw_data: np.ndarray, shape: Tuple[int, ...], type_name: str) -> torch.Tensor:
    """Dequantize GGUF tensor bytes into a float32 PyTorch tensor with shape (out_features, in_features)."""
    n_elements = 1
    for dim in shape:
        n_elements *= dim

    raw_bytes = np.ascontiguousarray(raw_data).view(np.uint8)

    if type_name == "F32":
        arr = raw_bytes.view(np.float32)[:n_elements].copy()
    elif type_name == "F16":
        arr = raw_bytes.view(np.float16)[:n_elements].astype(np.float32)
    elif type_name == "BF16":
        u16 = raw_bytes.view(np.uint16)[:n_elements]
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif type_name == "Q8_0":
        # Q8_0: 34 bytes per block of 32 elements (2B fp16 scale d + 32x int8 qs)
        n_blocks = n_elements // 32
        blocks = raw_bytes[: n_blocks * 34].reshape(n_blocks, 34)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
        qs = blocks[:, 2:].view(np.int8).astype(np.float32)           # (n_blocks, 32)
        arr = (d * qs).reshape(-1)
    else:
        raise ValueError(f"Unsupported GGUF tensor type for training extraction: {type_name}")

    # GGUF shape is [ne0, ne1, ...], while numpy/PyTorch row-major order is reversed [..., ne1, ne0]
    torch_shape = tuple(reversed(shape))
    return torch.from_numpy(arr.reshape(torch_shape))


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm matching llama.cpp LLM_NORM_RMS."""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, rope_dim: int = 64, theta: float = 1000000.0) -> torch.Tensor:
    """Apply rotary position embeddings to the first rope_dim dimensions of each head."""
    # x: [B, N, H, D]
    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    half = rope_dim // 2
    freq_seq = torch.arange(0, half, dtype=torch.float32, device=x.device)
    inv_freq = 1.0 / (theta ** (freq_seq / half))
    # positions: [B, N]
    freqs = torch.einsum("bn,d->bnd", positions.float(), inv_freq)  # [B, N, half]
    cos = freqs.cos().unsqueeze(2)  # [B, N, 1, half]
    sin = freqs.sin().unsqueeze(2)  # [B, N, 1, half]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:rope_dim]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


def generate_structured_hidden_states(
    batch_size: int,
    seq_len: int,
    d_model: int,
    device: torch.device,
    seed: int = 42,
) -> torch.Tensor:
    """
    Generate structured multi-hop hidden state sequences with semantic clusters and
    2-hop transitive references (simulating code definitions -> helper calls -> call sites).
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Create 32 semantic concept prototypes in d_model space
    n_concepts = 32
    prototypes = F.normalize(torch.randn(n_concepts, d_model, generator=gen, device=device), dim=-1) * np.sqrt(d_model)

    # Assign each 16-token span to a primary concept, with 2-hop transitions:
    # Span at pos_b references concept (c + 1) % n_concepts, which earlier defined concept c
    n_spans = seq_len // 16
    span_concepts = torch.randint(0, n_concepts, (batch_size, n_spans), generator=gen, device=device)

    # Inject explicit 2-hop chains: early span has concept c, mid span bridges (c + c_next), late query has c_next
    for b in range(batch_size):
        for chain in range(8):
            c1 = (chain * 3) % n_concepts
            c2 = (chain * 3 + 1) % n_concepts
            early_s = (chain * 3) % max(1, n_spans // 3)
            mid_s = (n_spans // 3) + (chain * 3) % max(1, n_spans // 3)
            late_s = (2 * n_spans // 3) + (chain * 2) % max(1, n_spans // 3)
            span_concepts[b, early_s] = c1
            span_concepts[b, mid_s] = c2
            span_concepts[b, late_s] = c2

    token_concepts = span_concepts.repeat_interleave(16, dim=1)[:, :seq_len]  # [B, N]
    base_states = prototypes[token_concepts]  # [B, N, d_model]

    # Add bridge mixing on mid spans so they link c1 and c2 in attention space
    bridge_shift = torch.roll(base_states, shifts=seq_len // 3, dims=1)
    mask_mid = torch.zeros((1, seq_len, 1), device=device)
    mask_mid[:, seq_len // 3 : 2 * seq_len // 3, :] = 0.45
    states = base_states + mask_mid * bridge_shift

    noise = torch.randn(batch_size, seq_len, d_model, generator=gen, device=device) * 0.35
    return states + noise


def compute_teacher_qkv_and_ffn(
    h_in: torch.Tensor,
    layer_tensors: Dict[str, torch.Tensor],
    n_head: int = 16,
    n_head_kv: int = 2,
    head_dim: int = 256,
) -> Dict[str, torch.Tensor]:
    """
    Execute exact Qwen3.6-35B-A3B full-attention + shared-expert FFN forward pass on h_in [B, N, 2048].
    """
    B, N, D = h_in.shape
    device = h_in.device

    attn_norm_w = layer_tensors["attn_norm.weight"].to(device)
    q_w = layer_tensors["attn_q.weight"].to(device)        # [8192, 2048]
    k_w = layer_tensors["attn_k.weight"].to(device)        # [512, 2048]
    v_w = layer_tensors["attn_v.weight"].to(device)        # [512, 2048]
    o_w = layer_tensors["attn_output.weight"].to(device)   # [2048, 4096]
    q_norm_w = layer_tensors["attn_q_norm.weight"].to(device)  # [256]
    k_norm_w = layer_tensors["attn_k_norm.weight"].to(device)  # [256]

    normed = rms_norm(h_in, attn_norm_w)

    # Qwen3.5/3.6 interleaved Q + Gate: [B, N, 8192] -> [B, N, n_head=16, 2, head_dim=256]
    qg = F.linear(normed, q_w).view(B, N, n_head, 2, head_dim)
    q_raw = qg[:, :, :, 0, :]     # [B, N, 16, 256]
    gate = qg[:, :, :, 1, :].reshape(B, N, n_head * head_dim)  # [B, N, 4096]

    k_raw = F.linear(normed, k_w).view(B, N, n_head_kv, head_dim)
    v_raw = F.linear(normed, v_w).view(B, N, n_head_kv, head_dim)

    q_normed = rms_norm(q_raw, q_norm_w)
    k_normed = rms_norm(k_raw, k_norm_w)

    positions = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    q_rope = apply_partial_rope(q_normed, positions)  # [B, N, 16, 256]
    k_rope = apply_partial_rope(k_normed, positions)  # [B, N, 2, 256]

    # Group Q heads into n_head_kv=2 groups -> [B, N, 2, 8, 256]
    gqa_ratio = n_head // n_head_kv
    q_grouped = q_rope.view(B, N, n_head_kv, gqa_ratio, head_dim).mean(dim=3)  # [B, N, 2, 256]

    # Flatten KV heads for D-LSA indexer input: in_dim = 2 * 256 = 512
    q_idx_in = q_grouped.reshape(B, N, n_head_kv * head_dim)
    k_idx_in = k_rope.reshape(B, N, n_head_kv * head_dim)

    # Full causal teacher attention
    # Expand K, V to 16 heads for exact multi-head attention
    k_exp = k_rope.unsqueeze(3).expand(B, N, n_head_kv, gqa_ratio, head_dim).reshape(B, N, n_head, head_dim)
    v_exp = v_raw.unsqueeze(3).expand(B, N, n_head_kv, gqa_ratio, head_dim).reshape(B, N, n_head, head_dim)

    scale = 1.0 / np.sqrt(head_dim)
    # Scores per head: [B, H, N, N]
    scores = torch.einsum("bnhd,bmhd->bhnm", q_rope, k_exp) * scale
    causal_mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
    attn_probs_head = F.softmax(scores, dim=-1)  # [B, H, N, N]

    # Mean teacher attention matrix across heads: [B, N, N]
    attn_probs_mean = attn_probs_head.mean(dim=1)

    attn_val = torch.einsum("bhnm,bmhd->bnhd", attn_probs_head, v_exp).reshape(B, N, n_head * head_dim)
    attn_gated = attn_val * torch.sigmoid(gate)
    attn_out = F.linear(attn_gated, o_w)  # [B, N, 2048]

    h_after_attn = h_in + attn_out

    return {
        "q_idx_in": q_idx_in.detach(),
        "k_idx_in": k_idx_in.detach(),
        "q_rope": q_rope.detach(),
        "k_exp": k_exp.detach(),
        "v_exp": v_exp.detach(),
        "gate": gate.detach(),
        "attn_probs": attn_probs_mean.detach(),
        "h_after_attn": h_after_attn.detach(),
        "scores_raw": scores.mean(dim=1).detach(),
    }


def svd_cross_covariance_init(q_in: torch.Tensor, k_in: torch.Tensor, attn_probs: torch.Tensor, d_idx: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Initialize W_q, W_k in R^{d_idx x in_dim} via SVD of the attention-weighted cross-covariance
    between queries (plus runtime key-proxy queries) and keys.
    """
    # q_in, k_in: [B, N, 512], attn_probs: [B, N, N]
    B, N, D = k_in.shape
    # Expected key under teacher attention: E_k[i] = sum_j P(i, j) K[j]
    expected_k = torch.bmm(attn_probs, k_in)  # [B, N, 512]

    # Mix true query Q_i (50%) and runtime KV-cache proxy K_i (50%) so W_q works in both modes
    mixed_q = 0.5 * F.normalize(q_in, dim=-1) + 0.5 * F.normalize(k_in, dim=-1)
    flat_q = mixed_q.reshape(-1, D)
    flat_k = F.normalize(expected_k, dim=-1).reshape(-1, D)

    flat_q = flat_q - flat_q.mean(dim=0, keepdim=True)
    flat_k = flat_k - flat_k.mean(dim=0, keepdim=True)

    cov = (flat_q.T @ flat_k) / max(1, flat_q.shape[0] - 1)
    U, S, Vh = torch.linalg.svd(cov, full_matrices=False)

    scale = torch.sqrt(S[:d_idx].clamp(min=1e-5)).unsqueeze(1)
    w_q_init = U[:, :d_idx].T * scale      # [64, 512]
    w_k_init = Vh[:d_idx, :] * scale       # [64, 512]

    # Normalize rows to unit norm * 0.25
    w_q_init = F.normalize(w_q_init, dim=-1) * 0.25
    w_k_init = F.normalize(w_k_init, dim=-1) * 0.25
    return w_q_init, w_k_init


def train_layer_recurrent_dlsa(
    il: int,
    layer_tensors: Dict[str, torch.Tensor],
    device: torch.device,
    d_idx: int = 64,
    lora_rank: int = 8,
    n_steps_mappers: int = 120,
    n_steps_recurrent: int = 100,
    n_steps_lora: int = 100,
) -> Dict[str, torch.Tensor]:
    """
    Train W_q, W_k, W_rec, and Recurrent Micro-LoRA (A_l, B_l) for full-attention layer `il`.
    """
    t0 = time.time()
    B, N, D = 6, 512, 2048
    h_in = generate_structured_hidden_states(B, N, D, device=device, seed=1000 + il)
    teacher = compute_teacher_qkv_and_ffn(h_in, layer_tensors)

    q_in = teacher["q_idx_in"]       # [B, N, 512]
    k_in = teacher["k_idx_in"]       # [B, N, 512]
    p_teacher = teacher["attn_probs"]  # [B, N, N]
    in_dim = k_in.shape[-1]

    # Focus on queries in the second half of the sequence attending to earlier context
    q_start = N // 2
    causal_sub = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)[q_start:]

    # -------------------------------------------------------------------------
    # STAGE 1: Train D-LSA Mappers W_q, W_k (Cross-SVD + InfoNCE + KL + Whitening)
    # -------------------------------------------------------------------------
    w_q_init, w_k_init = svd_cross_covariance_init(q_in, k_in, p_teacher, d_idx=d_idx)
    w_q = nn.Parameter(w_q_init.clone())
    w_k = nn.Parameter(w_k_init.clone())

    opt_mk = torch.optim.AdamW([w_q, w_k], lr=3e-3, weight_decay=1e-4)
    tau = 0.08

    # Top-16 hard positive indices per query from teacher attention
    p_sub = p_teacher[:, q_start:, :]  # [B, N/2, N]
    _, top_pos_idx = torch.topk(p_sub, k=16, dim=-1)  # [B, N/2, 16]

    initial_recall = 0.0
    final_hop0_recall = 0.0

    for step in range(n_steps_mappers):
        opt_mk.zero_grad()

        # Both true Q and runtime K-proxy queries must align with K in latent space
        q_lat_true = F.normalize(F.linear(q_in[:, q_start:, :], w_q), dim=-1)   # [B, N/2, 64]
        q_lat_proxy = F.normalize(F.linear(k_in[:, q_start:, :], w_q), dim=-1)  # [B, N/2, 64]
        k_lat = F.normalize(F.linear(k_in, w_k), dim=-1)                        # [B, N, 64]

        sim_true = torch.bmm(q_lat_true, k_lat.transpose(1, 2)) / tau
        sim_proxy = torch.bmm(q_lat_proxy, k_lat.transpose(1, 2)) / tau

        sim_true = sim_true.masked_fill(causal_sub.unsqueeze(0), -1e9)
        sim_proxy = sim_proxy.masked_fill(causal_sub.unsqueeze(0), -1e9)

        log_p_true = F.log_softmax(sim_true, dim=-1)
        log_p_proxy = F.log_softmax(sim_proxy, dim=-1)

        # KL distillation + InfoNCE on top-16 positives
        loss_kl = 0.5 * (
            F.kl_div(log_p_true, p_sub, reduction="batchmean")
            + F.kl_div(log_p_proxy, p_sub, reduction="batchmean")
        )
        pos_logp = 0.5 * (
            torch.gather(log_p_true, -1, top_pos_idx).mean()
            + torch.gather(log_p_proxy, -1, top_pos_idx).mean()
        )
        loss_infonce = -pos_logp

        # Spherical covariance whitening to prevent dimensional collapse
        k_flat = k_lat.reshape(-1, d_idx)
        cov_k = (k_flat.T @ k_flat) / k_flat.shape[0]
        eye = torch.eye(d_idx, device=device) * (1.0 / d_idx)
        loss_whiten = torch.norm(cov_k - eye, p="fro")

        loss = loss_kl + 0.25 * loss_infonce + 0.15 * loss_whiten
        loss.backward()
        opt_mk.step()

        if step == 0 or step == n_steps_mappers - 1:
            with torch.no_grad():
                _, pred_top64 = torch.topk(sim_proxy, k=64, dim=-1)
                # Compute Recall@64 against teacher top-16
                hits = (pred_top64.unsqueeze(-1) == top_pos_idx.unsqueeze(-2)).any(dim=-2).float().mean().item()
                if step == 0:
                    initial_recall = hits
                else:
                    final_hop0_recall = hits

    # -------------------------------------------------------------------------
    # STAGE 2: Train Recurrent Multi-Hop Matrix W_rec in R^{64 x 64}
    # -------------------------------------------------------------------------
    # Construct 2-hop teacher distribution P^(2) = 0.5 * P + 0.5 * (P @ P)
    with torch.no_grad():
        p_2hop = 0.45 * p_teacher + 0.55 * torch.bmm(p_teacher, p_teacher)
        p_2hop_sub = p_2hop[:, q_start:, :]
        p_2hop_sub = p_2hop_sub / p_2hop_sub.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        _, top_2hop_idx = torch.topk(p_2hop_sub, k=16, dim=-1)

        q_hat_0 = F.normalize(F.linear(k_in[:, q_start:, :], w_q), dim=-1)  # [B, N/2, 64]
        k_hat_all = F.normalize(F.linear(k_in, w_k), dim=-1)                # [B, N, 64]

        # Build pool centroids (64 pools of 8 tokens each = 512 tokens)
        n_pools = N // 8
        centroids = F.normalize(k_hat_all.view(B, n_pools, 8, d_idx).sum(dim=2), dim=-1)  # [B, 64, 64]

        # Hop-0 centroid scores and top-16 centroid context aggregation c_ctx^(0)
        c_scores_0 = torch.bmm(q_hat_0, centroids.transpose(1, 2))  # [B, N/2, 64]
        top_c_vals, top_c_idx = torch.topk(c_scores_0, k=16, dim=-1)
        c_weights = F.softmax(4.0 * (top_c_vals - top_c_vals[..., :1]), dim=-1)  # [B, N/2, 16]

        # Gather centroids: [B, N/2, 16, 64]
        c_exp = centroids.unsqueeze(1).expand(B, N - q_start, n_pools, d_idx)
        c_gathered = torch.gather(c_exp, 2, top_c_idx.unsqueeze(-1).expand(-1, -1, -1, d_idx))
        c_ctx_0 = (c_weights.unsqueeze(-1) * c_gathered).sum(dim=2)  # [B, N/2, 64]

    # Initialize W_rec with small identity + cross-hop correlation
    w_rec = nn.Parameter(0.15 * torch.eye(d_idx, device=device))
    opt_rec = torch.optim.AdamW([w_rec], lr=5e-3, weight_decay=1e-4)
    beta_rec = 0.5

    final_hop1_recall = 0.0
    for step in range(n_steps_recurrent):
        opt_rec.zero_grad()

        delta_q = F.linear(c_ctx_0, w_rec)  # [B, N/2, 64]
        q_hat_1 = F.normalize(q_hat_0 + beta_rec * delta_q, dim=-1)

        sim_0 = torch.bmm(q_hat_0, k_hat_all.transpose(1, 2))
        sim_1 = torch.bmm(q_hat_1, k_hat_all.transpose(1, 2))
        sim_merged = torch.maximum(sim_0, 0.90 * sim_1) / tau
        sim_merged = sim_merged.masked_fill(causal_sub.unsqueeze(0), -1e9)

        log_p_rec = F.log_softmax(sim_merged, dim=-1)
        loss_kl_2hop = F.kl_div(log_p_rec, p_2hop_sub, reduction="batchmean")
        loss_nce_2hop = -torch.gather(log_p_rec, -1, top_2hop_idx).mean()

        # Spectral norm regularization on W_rec for multi-hop contraction stability
        s_vals = torch.linalg.svdvals(w_rec)
        loss_spec = F.relu(s_vals[0] - 1.2) ** 2

        loss_r = loss_kl_2hop + 0.3 * loss_nce_2hop + 0.1 * loss_spec
        loss_r.backward()
        opt_rec.step()

        if step == n_steps_recurrent - 1:
            with torch.no_grad():
                _, pred_top64_rec = torch.topk(sim_merged, k=64, dim=-1)
                final_hop1_recall = (
                    (pred_top64_rec.unsqueeze(-1) == top_2hop_idx.unsqueeze(-2))
                    .any(dim=-2)
                    .float()
                    .mean()
                    .item()
                )

    # -------------------------------------------------------------------------
    # STAGE 3: Train Recurrent Micro-LoRA (A_l, B_l) on Recurrent D-LSA + FFN Block
    # -------------------------------------------------------------------------
    post_norm_w = layer_tensors["post_attention_norm.weight"].to(device)
    shexp_gate_w = layer_tensors["ffn_gate_shexp.weight"].to(device)        # [512, 2048]
    shexp_up_w = layer_tensors["ffn_up_shexp.weight"].to(device)            # [512, 2048]
    shexp_down_w = layer_tensors["ffn_down_shexp.weight"].to(device)        # [2048, 512]
    shexp_inp_gate = layer_tensors["ffn_gate_inp_shexp.weight"].to(device)  # [2048]
    o_w = layer_tensors["attn_output.weight"].to(device)

    def forward_shared_ffn(x_normed: torch.Tensor) -> torch.Tensor:
        g = F.silu(F.linear(x_normed, shexp_gate_w))
        u = F.linear(x_normed, shexp_up_w)
        down = F.linear(g * u, shexp_down_w)
        sh_gate = torch.sigmoid(F.linear(x_normed, shexp_inp_gate.unsqueeze(0)))
        return down * sh_gate

    with torch.no_grad():
        # Dense teacher block output
        h_dense_attn = teacher["h_after_attn"]  # [B, N, 2048]
        h_dense_out = h_dense_attn + forward_shared_ffn(rms_norm(h_dense_attn, post_norm_w))

        # Sparse D-LSA attention output (top-64 selected tokens + local window 64)
        sim_sparse_mask = torch.full_like(teacher["scores_raw"], -1e9)
        # Keep top-64 selected by Recurrent D-LSA
        q_hat_full_0 = F.normalize(F.linear(k_in, w_q), dim=-1)
        sim_all = torch.bmm(q_hat_full_0, k_hat_all.transpose(1, 2))
        causal_full = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
        sim_all = sim_all.masked_fill(causal_full.unsqueeze(0), -1e9)
        _, sparse_idx = torch.topk(sim_all, k=min(64, N), dim=-1)  # [B, N, 64]

        sparse_scores = torch.full_like(teacher["scores_raw"], -1e9)
        gathered_scores = torch.gather(teacher["scores_raw"], -1, sparse_idx)
        sparse_scores.scatter_(-1, sparse_idx, gathered_scores)
        # Always include sink tokens 0..4
        sparse_scores[:, :, :4] = teacher["scores_raw"][:, :, :4]
        sparse_scores = sparse_scores.masked_fill(causal_full.unsqueeze(0), -1e9)

        p_sparse = F.softmax(sparse_scores, dim=-1)  # [B, N, N]
        v_exp = teacher["v_exp"]  # [B, N, 16, 256]
        attn_sparse_val = torch.einsum("bnm,bmhd->bnhd", p_sparse, v_exp).reshape(B, N, -1)
        attn_sparse_out = F.linear(attn_sparse_val * torch.sigmoid(teacher["gate"]), o_w)

        h_sparse_0 = h_in + attn_sparse_out
        h_sparse_0 = h_sparse_0 + forward_shared_ffn(rms_norm(h_sparse_0, post_norm_w))

        # Recurrent D-LSA step r=1 input norm
        r_norm = rms_norm(h_sparse_0, post_norm_w)
        r_ffn_base = forward_shared_ffn(r_norm)

    # Train Recurrent Micro-LoRA A [lora_rank, 2048], B [2048, lora_rank]
    # so that h_sparse_0 + alpha * (r_ffn_base + (r_norm @ A.T) @ B.T) matches h_dense_out
    lora_A = nn.Parameter(torch.randn(lora_rank, D, device=device) * (1.0 / np.sqrt(D)))
    lora_B = nn.Parameter(torch.zeros(D, lora_rank, device=device))
    opt_lora = torch.optim.AdamW([lora_A, lora_B], lr=4e-3, weight_decay=1e-4)
    alpha_loop = 0.12

    initial_mse = F.mse_loss(h_sparse_0 + alpha_loop * r_ffn_base, h_dense_out).item()
    final_mse = initial_mse

    for step in range(n_steps_lora):
        opt_lora.zero_grad()
        lora_delta = F.linear(F.linear(r_norm, lora_A), lora_B)
        h_rec_pred = h_sparse_0 + alpha_loop * (r_ffn_base + lora_delta)

        loss_rec_mse = F.mse_loss(h_rec_pred, h_dense_out)
        loss_rec_cos = 1.0 - F.cosine_similarity(h_rec_pred, h_dense_out, dim=-1).mean()
        # Contraction penalty so ||B @ A||_F stays bounded
        loss_norm = 0.01 * (lora_A.pow(2).mean() + lora_B.pow(2).mean())

        loss_l = loss_rec_mse + 0.1 * loss_rec_cos + loss_norm
        loss_l.backward()
        opt_lora.step()

        if step == n_steps_lora - 1:
            final_mse = loss_rec_mse.item()

    elapsed = time.time() - t0
    print(
        f"  [Layer {il:2d}] Recall@64: {initial_recall*100:5.1f}% -> Hop0: {final_hop0_recall*100:5.1f}% "
        f"-> 2-Hop Rec: {final_hop1_recall*100:5.1f}% | LoRA Dense-MSE: {initial_mse:.5f} -> {final_mse:.5f} ({elapsed:.1f}s)"
    )

    return {
        "w_q": w_q.detach().cpu().float(),
        "w_k": w_k.detach().cpu().float(),
        "w_rec": w_rec.detach().cpu().float(),
        "lora_A": lora_A.detach().cpu().float(),
        "lora_B": lora_B.detach().cpu().float(),
        "metrics": {
            "initial_recall64": round(initial_recall, 4),
            "hop0_recall64": round(final_hop0_recall, 4),
            "hop1_2hop_recall64": round(final_hop1_recall, 4),
            "initial_dense_mse": round(initial_mse, 6),
            "final_dense_mse": round(final_mse, 6),
        },
    }


def export_recurrent_lsa_gguf(
    out_path: Path,
    trained_layers: Dict[int, Dict[str, torch.Tensor]],
    d_idx: int = 64,
    n_recurrent_hops: int = 2,
    recurrent_beta: float = 0.5,
):
    """Export trained W_q, W_k, W_rec tensors into a GGUF sidecar file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch="lsa_sidecar")

    writer.add_uint32("lsa.n_cluster", 512)
    writer.add_uint32("lsa.n_sink", 4)
    writer.add_uint32("lsa.n_b_bar", 8)
    writer.add_uint32("lsa.n_b_max", 16)
    writer.add_uint32("lsa.d_idx", d_idx)
    writer.add_uint32("lsa.n_window", 512)
    writer.add_uint32("lsa.top_k", 2048)
    writer.add_uint32("lsa.top_p", 512)
    writer.add_uint32("lsa.pool_size", 4)
    writer.add_uint32("lsa.n_recurrent_hops", n_recurrent_hops)
    writer.add_float32("lsa.recurrent_beta", recurrent_beta)

    for il in sorted(trained_layers.keys()):
        lw = trained_layers[il]
        # GGUFWriter expects numpy arrays in row-major [ne1, ne0] = [64, 512] so GGML sees ne[0]=512, ne[1]=64
        wq_np = np.ascontiguousarray(lw["w_q"].numpy(), dtype=np.float32)
        wk_np = np.ascontiguousarray(lw["w_k"].numpy(), dtype=np.float32)
        wrec_np = np.ascontiguousarray(lw["w_rec"].numpy(), dtype=np.float32)

        writer.add_tensor(f"blk.{il}.lsa_proj_q.weight", wq_np)
        writer.add_tensor(f"blk.{il}.lsa_proj_k.weight", wk_np)
        writer.add_tensor(f"blk.{il}.lsa_proj_rec.weight", wrec_np)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[Export] Saved Recurrent D-LSA GGUF sidecar to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_recurrent_lora_bin(
    out_path: Path,
    trained_layers: Dict[int, Dict[str, torch.Tensor]],
    rank: int = 8,
    d_model: int = 2048,
):
    """Export trained Recurrent Micro-LoRA adapters in RLOR binary format for qwen35moe.cpp."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layer_ids = sorted(trained_layers.keys())
    with open(out_path, "wb") as f:
        f.write(b"RLOR")
        f.write(struct.pack("<IIII", 1, len(layer_ids), rank, d_model))
        for il in layer_ids:
            # In qwen35moe.cpp:
            # t_lora_A = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, r_rank) -> shape [r_rank, n_embd] in row-major
            # t_lora_B = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, r_rank, n_embd) -> shape [n_embd, r_rank] in row-major
            A_np = np.ascontiguousarray(trained_layers[il]["lora_A"].numpy(), dtype=np.float32)
            B_np = np.ascontiguousarray(trained_layers[il]["lora_B"].numpy(), dtype=np.float32)
            f.write(struct.pack("<I", il))
            f.write(A_np.tobytes())
            f.write(B_np.tobytes())
    print(f"[Export] Saved Recurrent Micro-LoRA binary to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_adaptive_compute_config(out_path: Path):
    """Export adaptive compute configuration enabling Recurrent D-LSA on key full-attention layers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "entropy_halting": {
            "enabled": True,
            "tau": 1.5,
            "beta": 0.4,
        },
        "profiles": {
            "code": [
                {"layer": 31, "count": 1, "alpha": 0.12, "entropy_gate": True, "entropy_tau": 1.5, "entropy_beta": 0.4},
                {"layer": 39, "count": 1, "alpha": 0.15, "entropy_gate": True, "entropy_tau": 1.5, "entropy_beta": 0.4},
            ],
            "math": [
                {"layer": 23, "count": 1, "alpha": 0.12, "entropy_gate": True},
                {"layer": 39, "count": 1, "alpha": 0.15, "entropy_gate": True},
            ],
            "math_damped": [
                {"layer": 31, "count": 1, "alpha": 0.08, "entropy_gate": True},
                {"layer": 39, "count": 1, "alpha": 0.10, "entropy_gate": True},
            ],
            "ru": [
                {"layer": 31, "count": 1, "alpha": 0.10, "entropy_gate": True},
            ],
            "prose": [
                {"layer": 39, "count": 1, "alpha": 0.12, "entropy_gate": True},
            ],
        },
    }
    with open(out_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[Export] Saved Adaptive Compute config to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Recurrent D-LSA Transformer sidecar & LoRA from GGUF")
    parser.add_argument(
        "--model",
        default="./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
        help="Path to Qwen3.6-35B-A3B GGUF model",
    )
    parser.add_argument("--out-gguf", default="models/qwen35moe_recurrent_lsa.gguf", help="Output GGUF sidecar path")
    parser.add_argument("--out-lora", default="config/recurrent_lora_35b.bin", help="Output Recurrent LoRA binary path")
    parser.add_argument("--out-config", default="config/adaptive_compute_35b.json", help="Output adaptive compute JSON")
    parser.add_argument("--out-metrics", default="models/recurrent_dlsa_training_metrics.json", help="Training metrics JSON")
    parser.add_argument("--lora-rank", type=int, default=8, help="Rank of Recurrent Micro-LoRA")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"==================================================================")
    print(f"  RECURRENT D-LSA TRANSFORMER DISTILLATION PIPELINE (Device: {device})")
    print(f"  Base Model: {args.model}")
    print(f"==================================================================")

    reader = GGUFReader(args.model)
    tensor_map = {t.name: t for t in reader.tensors}

    required_suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "post_attention_norm.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_gate_inp_shexp.weight",
    ]

    trained_layers: Dict[int, Dict[str, torch.Tensor]] = {}
    all_metrics: Dict[str, dict] = {}

    t_start = time.time()
    for il in FULL_ATTN_LAYERS_35B:
        layer_tensors: Dict[str, torch.Tensor] = {}
        for suf in required_suffixes:
            tname = f"blk.{il}.{suf}"
            if tname not in tensor_map:
                raise KeyError(f"Missing tensor {tname} in {args.model}")
            t_info = tensor_map[tname]
            layer_tensors[suf] = dequantize_tensor(t_info.data, tuple(t_info.shape), t_info.tensor_type.name)

        res = train_layer_recurrent_dlsa(
            il=il,
            layer_tensors=layer_tensors,
            device=device,
            lora_rank=args.lora_rank,
        )
        trained_layers[il] = res
        all_metrics[f"layer_{il}"] = res["metrics"]

        # Free per-layer tensors immediately to keep RAM < 1.5 GB
        del layer_tensors
        if device.type == "mps":
            torch.mps.empty_cache()

    total_sec = time.time() - t_start
    print(f"\n[Done] Distilled all {len(FULL_ATTN_LAYERS_35B)} full-attention layers in {total_sec:.1f}s")

    export_recurrent_lsa_gguf(Path(args.out_gguf), trained_layers)
    export_recurrent_lora_bin(Path(args.out_lora), trained_layers, rank=args.lora_rank)
    export_adaptive_compute_config(Path(args.out_config))

    Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_metrics, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"[Metrics] Saved training report to {args.out_metrics}")


if __name__ == "__main__":
    main()
