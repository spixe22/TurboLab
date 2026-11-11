"""
Minimal PyTorch re-implementation of GLM-4.7-Flash (deepseek2 arch: MLA with absorbed
latent KV + sigmoid/softmax-gated MoE with shared expert) for gradient-based training of
looped blocks. Frozen weights are streamed from an fp16 per-layer cache (see
cache_fp16_layers.py), so only the layers needed at any moment are resident.

Shapes follow the GGUF numpy layout (reverse of ggml ne order).
"""
import math
import os
import torch
import torch.nn.functional as F

N_HEAD = 20
D_NOPE = 192
D_ROPE = 64
D_HEAD = D_NOPE + D_ROPE            # 256  (key_length_mla)
KV_RANK = 512
N_EXPERT = 64
N_USED = 4
EXP_SCALE = 1.8
EPS = 1e-5
ROPE_BASE = 1_000_000.0
N_DENSE_LEAD = 1
CACHE_DIR = "results/stage0/fp16cache"


def rms(x, w, eps=EPS):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def rope(x, pos, style="neox", base=ROPE_BASE):
    """x[..., T, ..., D_ROPE]: rotate last dim. pos: [T]. x must be [T, H, D] or [T, D]."""
    d = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos.float()[:, None] * inv[None, :]              # [T, d/2]
    cos, sin = ang.cos(), ang.sin()
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    xf = x.float()
    if style == "neox":
        a, b = xf[..., : d // 2], xf[..., d // 2:]
        out = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    else:
        a, b = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class Layer:
    """One frozen transformer block (weights loaded lazily from the fp16 cache)."""

    def __init__(self, idx, device="mps", dtype=torch.bfloat16, cache_dir=CACHE_DIR):
        self.idx, self.device, self.dtype = idx, device, dtype
        sd = torch.load(os.path.join(cache_dir, f"blk{idx}.pt"), map_location="cpu", mmap=True)
        self.w = {k: v.to(device=device, dtype=(torch.float32 if k.endswith("_norm") or k == "exp_bias" else dtype))
                  for k, v in sd.items()}

    def free(self):
        self.w = None

    # ---- attention (MLA, absorbed form: MQA over latent of width 512 + 64 rope) ----
    def attn(self, x, pos, rope_style):
        w = self.w
        xn = rms(x, w["attn_norm"])
        q = rms(xn @ w["q_a"].T, w["q_a_norm"]) @ w["q_b"].T               # [T, 5120]
        T = x.shape[0]
        q = q.view(T, N_HEAD, D_HEAD)
        q_nope, q_pe = q[..., :D_NOPE], rope(q[..., D_NOPE:], pos, rope_style)
        kv = xn @ w["kv_a"].T                                              # [T, 576]
        c = rms(kv[:, :KV_RANK], w["kv_a_norm"])
        k_pe = rope(kv[:, KV_RANK:], pos, rope_style)
        q_abs = torch.einsum("thd,hkd->thk", q_nope, w["k_b"])             # [T, H, 512]
        Q = torch.cat([q_abs, q_pe], -1).transpose(0, 1)                   # [H, T, 576]
        K = torch.cat([c, k_pe], -1)                                       # [T, 576] shared by all heads
        # explicit attention: K/V head dims differ (576 vs 512), so avoid fused SDPA
        s = torch.matmul(Q, K.T).float() * (1.0 / math.sqrt(D_HEAD))       # [H, T, T]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        s = s.masked_fill(~causal, float("-inf"))
        o = torch.matmul(torch.softmax(s, -1).to(c.dtype), c)              # [H, T, 512]
        o = torch.einsum("htk,hvk->thv", o, w["v_b"]).reshape(T, N_HEAD * D_HEAD)
        return o @ w["o"].T

    # ---- FFN ----
    def ffn(self, x, gating):
        w = self.w
        xn = rms(x, w["ffn_norm"])
        if self.idx < N_DENSE_LEAD:
            return (F.silu(xn @ w["gate"].T) * (xn @ w["up"].T)) @ w["down"].T
        logits = (xn.float() @ w["router"].float().T)
        probs = torch.sigmoid(logits) if gating == "sigmoid" else torch.softmax(logits, -1)
        top = torch.topk(probs + w["exp_bias"], N_USED, dim=-1).indices      # selection uses bias
        wt = probs.gather(-1, top)
        wt = wt / wt.sum(-1, keepdim=True).clamp_min(6.103515625e-5) * EXP_SCALE
        out = torch.zeros_like(xn)
        flat_e, flat_w = top.reshape(-1), wt.reshape(-1).to(xn.dtype)
        tok = torch.arange(xn.shape[0], device=xn.device).repeat_interleave(N_USED)
        for e in flat_e.unique().tolist():
            m = flat_e == e
            xs = xn[tok[m]]
            h = F.silu(xs @ w["gate_exps"][e].T) * (xs @ w["up_exps"][e].T)
            out.index_add_(0, tok[m], (h @ w["down_exps"][e].T) * flat_w[m, None])
        sh = (F.silu(xn @ w["gate_sh"].T) * (xn @ w["up_sh"].T)) @ w["down_sh"].T
        return out + sh

    def forward(self, x, pos, rope_style="normal", gating="sigmoid", return_mid=False):
        mid = x + self.attn(x, pos, rope_style)
        out = mid + self.ffn(mid, gating)
        return (mid, out) if return_mid else out
