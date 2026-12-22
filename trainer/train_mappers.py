#!/usr/bin/env python3
"""
Distilled Latent Sparse Attention (D-LSA) Mapper Trainer & GGUF Sidecar Exporter.

Trains lightweight orthogonal projection matrices W_q, W_k in R^{d_idx x in_dim}
per full-attention layer using KL-divergence distillation against exact causal
Grouped-Query Attention (GQA) long-range distributions, and exports a GGUF
sidecar compatible with llama.cpp's `--lsa-projections` flag.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import gguf
except ImportError:
    # Fallback to local llama.cpp gguf-py if available in repo
    repo_gguf = pathlib.Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py"
    if repo_gguf.exists():
        sys.path.insert(0, str(repo_gguf))
    import gguf


@dataclass
class DLSAHyperParams:
    n_cluster: int = 512
    n_sink: int = 4
    n_b_bar: int = 8
    n_b_max: int = 16
    d_idx: int = 64
    n_window: int = 512
    top_k: int = 2048
    top_p: int = 512
    pool_size: int = 4


@dataclass
class LayerAttentionSample:
    """
    Holds full-attention Q and K states for one sequence at one layer.
    q_full: [N, n_head, head_dim]
    k_full: [N, n_head_kv, head_dim]
    q_tail: [N, in_dim]  (concatenated RoPE tail features across KV heads)
    k_tail: [N, in_dim]  (concatenated RoPE tail features across KV heads, matching llama-lsa.cpp)
    """
    q_full: torch.Tensor
    k_full: torch.Tensor
    q_tail: torch.Tensor
    k_tail: torch.Tensor


class LatentAttentionMapper(nn.Module):
    """
    Low-rank L2-normalized index projection matrices W_q, W_k in R^{d_idx x in_dim}.
    Matches the exact row-major memory layout expected by llama_lsa_project_vec() in llama-lsa.cpp:
      out[d] = sum_j W[d, j] * in[j]
    """

    def __init__(self, in_dim: int = 768, d_idx: int = 64, init_temp: float = 16.0):
        super().__init__()
        self.in_dim = in_dim
        self.d_idx = d_idx
        self.w_q = nn.Linear(in_dim, d_idx, bias=False)
        self.w_k = nn.Linear(in_dim, d_idx, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))

        nn.init.orthogonal_(self.w_q.weight)
        nn.init.orthogonal_(self.w_k.weight)

    def project_q(self, x_q: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.w_q(x_q), p=2, dim=-1, eps=1e-6)

    def project_k(self, x_k: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.w_k(x_k), p=2, dim=-1, eps=1e-6)

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_idx = self.project_q(x_q)
        k_idx = self.project_k(x_k)
        temp = self.log_temp.exp().clamp(min=1.0, max=64.0)
        sim_matrix = torch.matmul(q_idx, k_idx.transpose(-1, -2)) * temp
        return sim_matrix, q_idx, k_idx

    def orthogonality_loss(self) -> torch.Tensor:
        eye = torch.eye(self.d_idx, device=self.w_q.weight.device, dtype=self.w_q.weight.dtype)
        gram_q = torch.matmul(self.w_q.weight, self.w_q.weight.t())
        gram_k = torch.matmul(self.w_k.weight, self.w_k.weight.t())
        return F.mse_loss(gram_q, eye) + F.mse_loss(gram_k, eye)

    @torch.no_grad()
    def init_cross_svd(self, q_tail: torch.Tensor, k_tail: torch.Tensor, teacher_probs: torch.Tensor, query_positions: torch.Tensor) -> None:
        """Cross-Covariance SVD warm-start: aligns i-th latent Q axis with i-th latent K axis."""
        q_sub = q_tail[query_positions].float()
        k_sub = k_tail[: teacher_probs.shape[1]].float()
        k_exp = torch.matmul(teacher_probs.float(), k_sub)
        c_qk = torch.matmul(q_sub.t(), k_exp).cpu() / max(1, len(query_positions))
        u, _, vh = torch.linalg.svd(c_qk, full_matrices=False)
        d = self.d_idx
        self.w_q.weight.copy_(u[:, :d].t().contiguous().to(self.w_q.weight.device))
        self.w_k.weight.copy_(vh[:d, :].contiguous().to(self.w_k.weight.device))


@torch.no_grad()
def compute_effective_rank(k_idx: torch.Tensor) -> float:
    """Computes effective rank Erank = exp(-sum p_i log p_i) of unit-norm latent keys (target >= 45/64)."""
    k_f = k_idx.detach().float().cpu()
    if k_f.shape[0] < 2:
        return 0.0
    s = torch.linalg.svdvals(k_f)
    eigs = s.pow(2)
    total = float(eigs.sum().item())
    if total <= 1e-12:
        return 0.0
    p = (eigs / total).clamp(min=1e-12)
    entropy = -float((p * torch.log(p)).sum().item())
    return float(math.exp(entropy))


def extract_kv_tail_features(
    q_heads: torch.Tensor,
    k_heads: torch.Tensor,
    in_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts the RoPE tail features from Q and K head tensors in the exact layout used by
    `llama_lsa_bucket_cache::sync_keys_from_kv_cache` in `src/llama-lsa.cpp`:
      - For each KV head h in 0 .. n_head_kv - 1:
        takes slice `[head_dim - dim_per_head : head_dim]` where `dim_per_head = in_dim // n_head_kv`.
      - For Q (which has `n_head = n_head_kv * gqa_ratio` heads):
        averages Q heads within each GQA group `[h * gqa_ratio : (h + 1) * gqa_ratio]`
        and takes the corresponding `[head_dim - dim_per_head : head_dim]` slice.

    Args:
        q_heads: [N, n_head, head_dim]
        k_heads: [N, n_head_kv, head_dim]
        in_dim:  Total projection input dimension (must be divisible by n_head_kv).
    Returns:
        (q_tail, k_tail) each of shape [N, in_dim]
    """
    seq_len, n_head, head_dim = q_heads.shape
    _, n_head_kv, k_head_dim = k_heads.shape
    assert head_dim == k_head_dim, f"Head dim mismatch: {head_dim} vs {k_head_dim}"
    assert n_head % n_head_kv == 0, f"n_head ({n_head}) must be a multiple of n_head_kv ({n_head_kv})"
    assert in_dim % n_head_kv == 0, f"in_dim ({in_dim}) must be divisible by n_head_kv ({n_head_kv})"

    dim_per_head = in_dim // n_head_kv
    assert dim_per_head <= head_dim, f"dim_per_head ({dim_per_head}) > head_dim ({head_dim})"
    rot_offset = head_dim - dim_per_head
    gqa_ratio = n_head // n_head_kv

    k_slice = k_heads[:, :, rot_offset:head_dim]  # [N, n_head_kv, dim_per_head]
    k_tail = k_slice.reshape(seq_len, in_dim).contiguous()

    q_grouped = q_heads.reshape(seq_len, n_head_kv, gqa_ratio, head_dim).mean(dim=2)
    q_slice = q_grouped[:, :, rot_offset:head_dim]
    q_tail = q_slice.reshape(seq_len, in_dim).contiguous()

    return q_tail, k_tail


def apply_rope_inplace(x: torch.Tensor, rope_dim: int, freq_base: float = 10000.0) -> torch.Tensor:
    """
    Applies standard Rotary Position Embedding (RoPE) to the first `rope_dim` dimensions
    of `x` (shape `[N, n_heads, head_dim]`).
    """
    seq_len, _, head_dim = x.shape
    rope_dim = min(rope_dim, head_dim)
    if rope_dim <= 0:
        return x
    half = rope_dim // 2
    inv_freq = 1.0 / (freq_base ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    positions = torch.arange(seq_len, dtype=torch.float32, device=x.device)
    freqs = torch.outer(positions, inv_freq)  # [N, half]
    cos = freqs.cos().unsqueeze(1)            # [N, 1, half]
    sin = freqs.sin().unsqueeze(1)            # [N, 1, half]

    x_rot = x[:, :, :rope_dim]
    x_pass = x[:, :, rope_dim:]
    x1 = x_rot[:, :, :half]
    x2 = x_rot[:, :, half : 2 * half]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


@torch.no_grad()
def compute_teacher_long_range_logits(
    q_full: torch.Tensor,
    k_full: torch.Tensor,
    query_positions: torch.Tensor,
    n_window: int,
    teacher_temp: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact teacher attention log-probabilities over long-range historical tokens
    j in [0, t - n_window) for a batch of query positions t >= n_window.

    Args:
        q_full:          [N, n_head, head_dim]
        k_full:          [N, n_head_kv, head_dim]
        query_positions: [B] 1D tensor of query indices (each >= n_window)
        n_window:        Local sliding window excluded from long-range distillation
        teacher_temp:    Softmax temperature for sharpening teacher distribution
    Returns:
        teacher_probs:   [B, max_hist_len] target distribution P_l(t, j)
        valid_mask:      [B, max_hist_len] boolean mask (True where j < t - n_window)
    """
    _, n_head, head_dim = q_full.shape
    _, n_head_kv, _ = k_full.shape
    gqa_ratio = n_head // n_head_kv
    scale = 1.0 / (math.sqrt(head_dim) * max(teacher_temp, 1e-4))

    max_t = int(query_positions.max().item())
    max_hist_len = max_t - n_window + 1
    assert max_hist_len > 0

    # Gather queries: [B, n_head_kv, gqa_ratio, head_dim]
    q_batch = q_full[query_positions].reshape(len(query_positions), n_head_kv, gqa_ratio, head_dim)
    # Historical keys: [max_hist_len, n_head_kv, head_dim]
    k_hist = k_full[:max_hist_len]

    # Dot product per KV head group: [B, n_head_kv, gqa_ratio, max_hist_len]
    scores = torch.einsum("bhgd,jkd->bhgj", q_batch, k_hist)
    # Wait: einsum above has k and h separate; we want matching KV head h!
    scores = torch.einsum("bhgd,jhd->bhgj", q_batch, k_hist) * scale
    # Max-pool over GQA query heads and KV heads so any head's retrieval peak is preserved
    agg_scores = scores.amax(dim=(1, 2))  # [B, max_hist_len]

    j_idx = torch.arange(max_hist_len, device=q_full.device).unsqueeze(0)  # [1, max_hist_len]
    cutoff = (query_positions - n_window + 1).unsqueeze(1)                 # [B, 1]
    valid_mask = j_idx < cutoff                                            # [B, max_hist_len]

    masked_scores = agg_scores.masked_fill(~valid_mask, -1e9)
    teacher_probs = F.softmax(masked_scores, dim=-1)
    return teacher_probs, valid_mask


def compute_dlsa_kl_loss(
    mapper: LatentAttentionMapper,
    sample: LayerAttentionSample,
    query_positions: torch.Tensor,
    n_window: int,
    teacher_temp: float = 0.5,
    orth_weight: float = 1e-3,
    whiten_weight: float = 0.25,
) -> Tuple[torch.Tensor, float, float]:
    """
    Computes forward KL divergence D_KL(P_teacher || P_student) + orthogonality + spherical whitening,
    and returns (loss, recall_at_k_estimate, effective_rank).
    """
    teacher_probs, valid_mask = compute_teacher_long_range_logits(
        sample.q_full, sample.k_full, query_positions, n_window=n_window, teacher_temp=teacher_temp
    )
    max_hist_len = teacher_probs.shape[1]

    q_in = sample.q_tail[query_positions]       # [B, in_dim]
    k_in = sample.k_tail[:max_hist_len]         # [max_hist_len, in_dim]

    student_logits, _, k_idx = mapper(q_in, k_in)   # [B, max_hist_len]
    student_logits = student_logits.masked_fill(~valid_mask, -1e9)
    student_log_probs = F.log_softmax(student_logits, dim=-1)

    # Analytical KL(P || Q) = sum P * (log P - log Q) over valid historical positions
    log_teacher = torch.log(teacher_probs.clamp(min=1e-12))
    kl_per_pos = teacher_probs * (log_teacher - student_log_probs)
    kl_per_pos = kl_per_pos.masked_fill(~valid_mask, 0.0)
    kl_loss = kl_per_pos.sum(dim=-1).mean()

    # Spherical whitening prevents subspace collapse in Ward clustering
    cov_k = torch.matmul(k_idx.t(), k_idx) / max(1, k_idx.shape[0])
    target_cov = torch.eye(mapper.d_idx, device=k_idx.device, dtype=k_idx.dtype) / float(mapper.d_idx)
    whiten_loss = torch.norm(cov_k - target_cov, p="fro")

    total_loss = kl_loss + orth_weight * mapper.orthogonality_loss() + whiten_weight * whiten_loss

    # Compute Recall@K (how many of teacher's top-8 historical needles fall in student's top-64)
    with torch.no_grad():
        top_m = min(8, max_hist_len)
        top_k_eval = min(64, max(16, max_hist_len // 4))
        teacher_top_m = teacher_probs.topk(top_m, dim=-1).indices        # [B, top_m]
        student_top_k = student_logits.topk(top_k_eval, dim=-1).indices  # [B, top_k_eval]
        hits = (teacher_top_m.unsqueeze(-1) == student_top_k.unsqueeze(1)).any(dim=-1).float()
        recall = float(hits.mean().item())
        erank = compute_effective_rank(k_idx)

    return total_loss, recall, erank


def train_layer_mapper(
    layer_id: int,
    samples: List[LayerAttentionSample],
    in_dim: int,
    hparams: DLSAHyperParams,
    epochs: int = 15,
    batch_queries: int = 64,
    lr: float = 3e-3,
    teacher_temp: float = 0.5,
    device: str = "cpu",
) -> Tuple[LatentAttentionMapper, Dict[str, float]]:
    """
    Trains a LatentAttentionMapper for a single full-attention layer.
    """
    mapper = LatentAttentionMapper(in_dim=in_dim, d_idx=hparams.d_idx).to(device)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    dev_samples = [
        LayerAttentionSample(
            q_full=s.q_full.to(device),
            k_full=s.k_full.to(device),
            q_tail=s.q_tail.to(device),
            k_tail=s.k_tail.to(device),
        )
        for s in samples
    ]

    # Cross-Covariance SVD warm-start on first valid calibration sequence
    for sample in dev_samples:
        if sample.q_full.shape[0] > hparams.n_window + 16:
            q_init = torch.arange(hparams.n_window + 8, sample.q_full.shape[0], device=device)[:256]
            t_probs, _ = compute_teacher_long_range_logits(
                sample.q_full, sample.k_full, q_init, n_window=hparams.n_window, teacher_temp=teacher_temp
            )
            mapper.init_cross_svd(sample.q_tail, sample.k_tail, t_probs, q_init)
            break

    initial_loss = None
    initial_recall = None
    final_loss = 0.0
    final_recall = 0.0
    final_erank = 0.0

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_recall = 0.0
        epoch_erank = 0.0
        n_steps = 0

        for sample in dev_samples:
            seq_len = sample.q_full.shape[0]
            if seq_len <= hparams.n_window + 8:
                continue

            valid_queries = torch.arange(hparams.n_window + 8, seq_len, device=device)
            perm = valid_queries[torch.randperm(len(valid_queries), device=device)]

            for i in range(0, len(perm), batch_queries):
                q_pos = perm[i : i + batch_queries]
                if len(q_pos) == 0:
                    continue

                optimizer.zero_grad()
                loss, recall, erank = compute_dlsa_kl_loss(
                    mapper,
                    sample,
                    q_pos,
                    n_window=hparams.n_window,
                    teacher_temp=teacher_temp,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                epoch_recall += recall
                epoch_erank += erank
                n_steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, n_steps)
        avg_recall = epoch_recall / max(1, n_steps)
        avg_erank = epoch_erank / max(1, n_steps)
        if initial_loss is None:
            initial_loss = avg_loss
            initial_recall = avg_recall
        final_loss = avg_loss
        final_recall = avg_recall
        final_erank = avg_erank

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 3) == 0:
            print(
                f"  [Layer {layer_id:02d}] Epoch {epoch:02d}/{epochs:02d} | "
                f"Loss: {avg_loss:.4f} | Recall@K: {avg_recall * 100:.1f}% | "
                f"Erank: {avg_erank:.1f}/{hparams.d_idx} | Temp: {mapper.log_temp.exp().item():.1f}"
            )

    metrics = {
        "initial_loss": float(initial_loss or 0.0),
        "final_loss": float(final_loss),
        "initial_recall": float(initial_recall or 0.0),
        "final_recall": float(final_recall),
        "final_erank": float(final_erank),
    }
    return mapper.cpu(), metrics


def dequantize_gguf_tensor(tensor: gguf.ReaderTensor) -> np.ndarray:
    """Dequantizes a GGUF ReaderTensor to float32 numpy array."""
    t_type = tensor.tensor_type
    if t_type == gguf.GGMLQuantizationType.F32:
        return np.array(tensor.data, dtype=np.float32)
    if t_type == gguf.GGMLQuantizationType.F16:
        return np.array(tensor.data, dtype=np.float16).astype(np.float32)
    if hasattr(gguf, "quants") and hasattr(gguf.quants, "dequantize"):
        return gguf.quants.dequantize(tensor.data, t_type).astype(np.float32)
    raise ValueError(f"Unsupported GGUF tensor quantization type: {t_type}")


def build_samples_from_gguf(
    gguf_path: str,
    target_layers: Optional[List[int]] = None,
    seq_len: int = 1024,
    n_sequences: int = 4,
    n_window: int = 256,
    in_dim_override: int = 0,
    seed: int = 42,
) -> Tuple[Dict[int, List[LayerAttentionSample]], int, DLSAHyperParams]:
    """
    Reads Q and K projection weights from a GGUF model file for all full-attention layers
    and generates long-range needle-in-a-haystack calibration sequences so that W_q and W_k
    learn the exact subspace alignment of each layer's Q/K projections under RoPE.
    """
    reader = gguf.GGUFReader(gguf_path)

    def get_kv_int(suffix: str, default: int) -> int:
        for field_name, field_obj in reader.fields.items():
            if field_name.endswith(suffix):
                return int(field_obj.parts[field_obj.data[0]][0])
        return default

    def get_kv_float(suffix: str, default: float) -> float:
        for field_name, field_obj in reader.fields.items():
            if field_name.endswith(suffix):
                return float(field_obj.parts[field_obj.data[0]][0])
        return default

    n_embd = get_kv_int(".embedding_length", 1024)
    n_head = get_kv_int(".attention.head_count", 16)
    n_head_kv = get_kv_int(".attention.head_count_kv", 4)
    head_dim = get_kv_int(".attention.key_length", n_embd // max(1, n_head))
    rope_dim = get_kv_int(".rope.dimension_count", min(64, head_dim))
    rope_freq_base = get_kv_float(".rope.freq_base", 10000.0)

    # Discover layers with attn_q.weight, attn_k.weight, and optional Q/K RMSNorm weights (Qwen3.5/3.8, Gemma4)
    q_tensors: Dict[int, gguf.ReaderTensor] = {}
    k_tensors: Dict[int, gguf.ReaderTensor] = {}
    q_norm_tensors: Dict[int, gguf.ReaderTensor] = {}
    k_norm_tensors: Dict[int, gguf.ReaderTensor] = {}
    rms_eps = get_kv_float(".attention.layer_norm_rms_epsilon", 1e-6)
    for t in reader.tensors:
        if not t.name.startswith("blk."):
            continue
        il = int(t.name.split(".")[1])
        if t.name.endswith(".attn_q.weight"):
            q_tensors[il] = t
        elif t.name.endswith(".attn_k.weight"):
            k_tensors[il] = t
        elif t.name.endswith(".attn_q_norm.weight"):
            q_norm_tensors[il] = t
        elif t.name.endswith(".attn_k_norm.weight"):
            k_norm_tensors[il] = t

    available_layers = sorted(set(q_tensors.keys()) & set(k_tensors.keys()))
    if target_layers:
        available_layers = [l for l in available_layers if l in target_layers]
    if not available_layers:
        raise RuntimeError(f"No matching blk.<il>.attn_{{q,k}}.weight tensors found in {gguf_path}")

    # Default in_dim matches the KV RoPE tail or full KV dimension (up to 768)
    dim_per_head = min(head_dim, (in_dim_override // n_head_kv) if in_dim_override > 0 else min(head_dim, 768 // n_head_kv))
    in_dim = dim_per_head * n_head_kv

    print(
        f"Loaded GGUF '{gguf_path}': layers={available_layers}, n_embd={n_embd}, "
        f"n_head={n_head}, n_head_kv={n_head_kv}, head_dim={head_dim}, in_dim={in_dim}"
    )

    rng = torch.Generator().manual_seed(seed)
    layer_samples: Dict[int, List[LayerAttentionSample]] = {}

    for il in available_layers:
        wq_np = dequantize_gguf_tensor(q_tensors[il])
        wk_np = dequantize_gguf_tensor(k_tensors[il])

        wq = torch.from_numpy(wq_np).reshape(-1, n_embd)
        wk = torch.from_numpy(wk_np).reshape(n_head_kv * head_dim, n_embd)
        # Handle gated Q projections (e.g. Qwen3.5 where attn_q outputs 2 * n_head * head_dim)
        if wq.shape[0] == 2 * n_head * head_dim:
            wq = wq.reshape(n_head, 2, head_dim, n_embd)[:, 0, :, :].reshape(n_head * head_dim, n_embd)
        else:
            wq = wq[: n_head * head_dim, :]

        q_norm_w = torch.from_numpy(dequantize_gguf_tensor(q_norm_tensors[il])).reshape(head_dim) if il in q_norm_tensors else None
        k_norm_w = torch.from_numpy(dequantize_gguf_tensor(k_norm_tensors[il])).reshape(head_dim) if il in k_norm_tensors else None

        samples_for_layer: List[LayerAttentionSample] = []
        for s_idx in range(n_sequences):
            # Create structured hidden states with repeating semantic "needles" across long range
            n_clusters_sem = 32
            prototypes = F.normalize(torch.randn(n_clusters_sem, n_embd, generator=rng), dim=-1) * 2.5
            assign = torch.randint(0, n_clusters_sem, (seq_len,), generator=rng)
            noise = torch.randn(seq_len, n_embd, generator=rng) * 0.25
            h = F.rms_norm(prototypes[assign] + noise, (n_embd,))

            q_raw = F.linear(h, wq).reshape(seq_len, n_head, head_dim)
            k_raw = F.linear(h, wk).reshape(seq_len, n_head_kv, head_dim)
            if q_norm_w is not None:
                q_raw = F.rms_norm(q_raw, (head_dim,), q_norm_w, eps=rms_eps)
            if k_norm_w is not None:
                k_raw = F.rms_norm(k_raw, (head_dim,), k_norm_w, eps=rms_eps)

            q_rope = apply_rope_inplace(q_raw, rope_dim=rope_dim, freq_base=rope_freq_base)
            k_rope = apply_rope_inplace(k_raw, rope_dim=rope_dim, freq_base=rope_freq_base)

            q_tail, k_tail = extract_kv_tail_features(q_rope, k_rope, in_dim=in_dim)
            samples_for_layer.append(
                LayerAttentionSample(q_full=q_rope, k_full=k_rope, q_tail=q_tail, k_tail=k_tail)
            )
        layer_samples[il] = samples_for_layer

    hparams = DLSAHyperParams(
        n_cluster=min(512, max(64, seq_len // 2)),
        n_window=n_window,
        top_k=min(2048, max(128, seq_len // 2)),
        top_p=min(512, max(32, seq_len // 8)),
    )
    return layer_samples, in_dim, hparams


def export_to_gguf(
    mappers: Dict[int, LatentAttentionMapper],
    output_path: str,
    hparams: DLSAHyperParams,
    use_fp16: bool = False,
) -> None:
    """
    Exports trained LatentAttentionMapper weights and LSA hyperparameters to a
    standalone GGUF sidecar file compatible with `llama_lsa_bucket_cache::load_from_gguf`.
    """
    writer = gguf.GGUFWriter(output_path, "lsa_sidecar")

    writer.add_uint32("lsa.n_cluster", int(hparams.n_cluster))
    writer.add_uint32("lsa.n_sink", int(hparams.n_sink))
    writer.add_uint32("lsa.n_b_bar", int(hparams.n_b_bar))
    writer.add_uint32("lsa.n_b_max", int(hparams.n_b_max))
    writer.add_uint32("lsa.d_idx", int(hparams.d_idx))
    writer.add_uint32("lsa.n_window", int(hparams.n_window))
    writer.add_uint32("lsa.top_k", int(hparams.top_k))
    writer.add_uint32("lsa.top_p", int(hparams.top_p))
    writer.add_uint32("lsa.pool_size", int(hparams.pool_size))

    dtype = np.float16 if use_fp16 else np.float32
    for layer_id in sorted(mappers.keys()):
        mapper = mappers[layer_id]
        # Shape in PyTorch is [d_idx=64, in_dim].
        # In GGUF / GGML, a 2D numpy array of shape (d_idx, in_dim) has ne[0] = in_dim, ne[1] = d_idx,
        # which matches `tensor_in_dim = t->ne[0]` and `tensor_d_idx = t->ne[1]` in llama-lsa.cpp!
        wq_np = mapper.w_q.weight.detach().cpu().numpy().astype(dtype)
        wk_np = mapper.w_k.weight.detach().cpu().numpy().astype(dtype)

        writer.add_tensor(f"blk.{layer_id}.lsa_proj_q.weight", wq_np)
        writer.add_tensor(f"blk.{layer_id}.lsa_proj_k.weight", wk_np)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Exported GGUF sidecar with {len(mappers)} layers to '{output_path}'")


def export_to_safetensors(mappers: Dict[int, LatentAttentionMapper], output_path: str) -> None:
    """Optional export to .safetensors format."""
    from safetensors.torch import save_file

    tensors: Dict[str, torch.Tensor] = {}
    for layer_id in sorted(mappers.keys()):
        tensors[f"blk.{layer_id}.lsa_proj_q.weight"] = mappers[layer_id].w_q.weight.detach().cpu().contiguous()
        tensors[f"blk.{layer_id}.lsa_proj_k.weight"] = mappers[layer_id].w_k.weight.detach().cpu().contiguous()
    save_file(tensors, output_path)
    print(f"Exported SafeTensors sidecar to '{output_path}'")


def convert_pt_checkpoint_to_gguf(pt_path: str, output_path: str, hparams: DLSAHyperParams, use_fp16: bool = True) -> None:
    """Converts a Prefrontal-AI .pt checkpoint ({il}.W_Q_idx, {il}.W_K_idx) to a verified llama.cpp GGUF sidecar."""
    state = torch.load(pt_path, map_location="cpu", weights_only=False)
    layers: Dict[int, Dict[str, torch.Tensor]] = {}
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            continue
        parts = k.split(".")
        if len(parts) == 2 and parts[0].isdigit():
            il = int(parts[0])
            if parts[1] == "W_Q_idx":
                layers.setdefault(il, {})["q"] = v.float()
            elif parts[1] == "W_K_idx":
                layers.setdefault(il, {})["k"] = v.float()
    if not layers:
        raise RuntimeError(f"No '<il>.W_Q_idx' / '<il>.W_K_idx' tensors found in {pt_path}")

    writer = gguf.GGUFWriter(output_path, "lsa_sidecar")
    writer.add_uint32("lsa.n_cluster", int(hparams.n_cluster))
    writer.add_uint32("lsa.n_sink", int(hparams.n_sink))
    writer.add_uint32("lsa.n_b_bar", int(hparams.n_b_bar))
    writer.add_uint32("lsa.n_b_max", int(hparams.n_b_max))
    writer.add_uint32("lsa.d_idx", int(hparams.d_idx))
    writer.add_uint32("lsa.n_window", int(hparams.n_window))
    writer.add_uint32("lsa.top_k", int(hparams.top_k))
    writer.add_uint32("lsa.top_p", int(hparams.top_p))
    writer.add_uint32("lsa.pool_size", int(hparams.pool_size))

    dtype = np.float16 if use_fp16 else np.float32
    for il in sorted(layers.keys()):
        for tag in ("q", "k"):
            w = layers[il][tag]
            # Expected C++ row-major shape: (d_idx=64, in_dim), so GGUF ne[0]=in_dim, ne[1]=d_idx
            if w.shape[1] == hparams.d_idx and w.shape[0] != hparams.d_idx:
                w = w.t().contiguous()
            assert w.shape[0] == hparams.d_idx, f"Unexpected shape {tuple(w.shape)} for layer {il} {tag}"
            writer.add_tensor(f"blk.{il}.lsa_proj_{tag}.weight", w.numpy().astype(dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Converted {len(layers)} layers from '{pt_path}' -> '{output_path}' ({'FP16' if use_fp16 else 'FP32'})")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train D-LSA Latent Mappers and Export GGUF Sidecar")
    parser.add_argument("--gguf-model", type=str, default="", help="Path to input GGUF model")
    parser.add_argument("--from-pt-checkpoint", type=str, default="", help="Convert Prefrontal-AI .pt mapper checkpoint directly to GGUF")
    parser.add_argument("--output", type=str, required=True, help="Output GGUF sidecar path")
    parser.add_argument("--export-safetensors", type=str, default="", help="Optional path to also export .safetensors")
    parser.add_argument("--layers", type=str, default="", help="Comma-separated layer IDs (default: all attention layers)")
    parser.add_argument("--seq-len", type=int, default=1024, help="Calibration sequence length")
    parser.add_argument("--n-sequences", type=int, default=4, help="Number of calibration sequences")
    parser.add_argument("--n-window", type=int, default=256, help="Local sliding window size")
    parser.add_argument("--d-idx", type=int, default=64, help="Latent index dimension (must be 64 for llama.cpp)")
    parser.add_argument("--in-dim", type=int, default=0, help="Override input feature dimension (0 = auto)")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per layer")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    parser.add_argument("--fp16", action="store_true", help="Export weights in FP16 instead of FP32")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (cpu, mps, cuda)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.from_pt_checkpoint:
        export_hparams = DLSAHyperParams(d_idx=args.d_idx)
        convert_pt_checkpoint_to_gguf(args.from_pt_checkpoint, args.output, export_hparams, use_fp16=args.fp16)
        return 0
    if not args.gguf_model:
        raise SystemExit("error: either --gguf-model or --from-pt-checkpoint is required")
    target_layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else None

    layer_samples, in_dim, hparams = build_samples_from_gguf(
        gguf_path=args.gguf_model,
        target_layers=target_layers,
        seq_len=args.seq_len,
        n_sequences=args.n_sequences,
        n_window=args.n_window,
        in_dim_override=args.in_dim,
    )
    hparams.d_idx = args.d_idx

    trained_mappers: Dict[int, LatentAttentionMapper] = {}
    for il, samples in sorted(layer_samples.items()):
        mapper, _ = train_layer_mapper(
            layer_id=il,
            samples=samples,
            in_dim=in_dim,
            hparams=hparams,
            epochs=args.epochs,
            lr=args.lr,
            device=args.device,
        )
        trained_mappers[il] = mapper

    # Standardize runtime hyperparameters to LSA_SPEC defaults for inference
    export_hparams = DLSAHyperParams(
        n_cluster=512,
        n_sink=4,
        n_b_bar=8,
        n_b_max=16,
        d_idx=args.d_idx,
        n_window=512,
        top_k=2048,
        top_p=512,
        pool_size=4,
    )
    export_to_gguf(trained_mappers, args.output, export_hparams, use_fp16=args.fp16)
    if args.export_safetensors:
        export_to_safetensors(trained_mappers, args.export_safetensors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
