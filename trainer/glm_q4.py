"""
Memory-safe on-the-fly Q4_K / Q6_K PyTorch MPS model runner for GLM-4.7-Flash.
Keeps small dense tensors (attention, norms, router, shared expert) in bfloat16/float32 on MPS,
and stores large MoE experts + output.weight in compact uint8 quantized blocks (~12.15 GB for layers 16..46 + head),
dequantizing per-layer on MPS cleanly inside gradient checkpoints with zero SSD swap.
"""
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../llama.cpp/gguf-py")))
import gguf  # noqa: E402

MODEL_PATH = "./models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf"

N_HEAD = 20
D_NOPE = 192
D_ROPE = 64
D_HEAD = D_NOPE + D_ROPE  # 256
KV_RANK = 512
N_EXPERT = 64
N_USED = 4
EXP_SCALE = 1.8
EPS = 1e-5
ROPE_BASE = 1_000_000.0
N_DENSE_LEAD = 1

_MAP_SMALL = {
    "attn_norm": "attn_norm",
    "attn_q_a": "q_a",
    "attn_q_a_norm": "q_a_norm",
    "attn_q_b": "q_b",
    "attn_kv_a_mqa": "kv_a",
    "attn_kv_a_norm": "kv_a_norm",
    "attn_k_b": "k_b",
    "attn_v_b": "v_b",
    "attn_output": "o",
    "ffn_norm": "ffn_norm",
    "ffn_gate_inp": "router",
    "exp_probs_b": "exp_bias",
    "ffn_gate_shexp": "gate_sh",
    "ffn_up_shexp": "up_sh",
    "ffn_down_shexp": "down_sh",
    "ffn_gate": "gate",
    "ffn_up": "up",
    "ffn_down": "down",
}

_MAP_EXP = {
    "ffn_gate_exps": "gate_exps",
    "ffn_up_exps": "up_exps",
    "ffn_down_exps": "down_exps",
}


def rms(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def rope(x: torch.Tensor, pos: torch.Tensor, style: str = "normal", base: float = ROPE_BASE) -> torch.Tensor:
    """x: [..., T, H, D] or [..., T, D], pos: [T]."""
    d = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos.float()[:, None] * inv[None, :]  # [T, d/2]
    cos, sin = ang.cos(), ang.sin()
    t_dim = -3 if x.dim() >= 3 and x.shape[-2] == N_HEAD else -2
    while cos.dim() < x.dim():
        if t_dim == -3 and cos.dim() == 2:
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
        else:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
    xf = x.float()
    if style == "neox":
        a, b = xf[..., : d // 2], xf[..., d // 2 :]
        out = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    else:
        a, b = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


def dequant_q4_k_mps(raw_u8: torch.Tensor, out_shape, dtype=torch.bfloat16) -> torch.Tensor:
    flat = raw_u8.reshape(-1, 144)
    nb = flat.shape[0]
    d = flat[:, :2].contiguous().view(torch.float16).float()
    dmin = flat[:, 2:4].contiguous().view(torch.float16).float()
    sc_raw = flat[:, 4:16].reshape(nb, 3, 4).to(torch.int32)
    db, mb, md = sc_raw[:, 0, :], sc_raw[:, 1, :], sc_raw[:, 2, :]
    sc = torch.cat([db & 0x3F, (md & 0x0F) | ((db >> 2) & 0x30)], dim=-1).float()
    mn = torch.cat([mb & 0x3F, (md >> 4) | ((mb >> 2) & 0x30)], dim=-1).float()
    dl = (d * sc).unsqueeze(-1)
    dm = (dmin * mn).unsqueeze(-1)
    qs = flat[:, 16:].reshape(nb, 4, 1, 32).to(torch.int32)
    sh = torch.tensor([0, 4], device=raw_u8.device, dtype=torch.int32).view(1, 1, 2, 1)
    qs = ((qs >> sh) & 0x0F).reshape(nb, 8, 32).float()
    return (dl * qs - dm).reshape(out_shape).to(dtype)


def dequant_q6_k_mps(raw_u8: torch.Tensor, out_shape, dtype=torch.bfloat16) -> torch.Tensor:
    flat = raw_u8.reshape(-1, 210)
    nb = flat.shape[0]
    ql = flat[:, :128].reshape(nb, 2, 1, 64).to(torch.int32)
    qh = flat[:, 128:192].reshape(nb, 2, 1, 32).to(torch.int32)
    scales = flat[:, 192:208].contiguous().view(torch.int8).float()
    d = flat[:, 208:210].contiguous().view(torch.float16).float()
    dl = (d * scales).unsqueeze(-1)
    sh_l = torch.tensor([0, 4], device=raw_u8.device, dtype=torch.int32).view(1, 1, 2, 1)
    sh_h = torch.tensor([0, 2, 4, 6], device=raw_u8.device, dtype=torch.int32).view(1, 1, 4, 1)
    ql = ((ql >> sh_l) & 0x0F).reshape(nb, 8, 32)
    qh = ((qh >> sh_h) & 0x03).reshape(nb, 8, 32)
    q = ((ql | (qh << 4)) - 32).reshape(nb, 16, 16).float()
    return (dl * q).reshape(out_shape).to(dtype)


def _deq_to_torch(t, dtype=torch.bfloat16) -> torch.Tensor:
    arr = gguf.quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(arr.copy()).to(dtype)


class Q4Layer:
    """Single GLM-4.7-Flash layer: small weights resident on MPS, MoE experts stored compressed in uint8 on CPU."""

    def __init__(self, idx: int, by_name: dict, device: str = "mps", dtype: torch.dtype = torch.bfloat16):
        self.idx = idx
        self.device = device
        self.dtype = dtype
        self.w = {}
        self.q_exp = {}

        for gkey, lkey in _MAP_SMALL.items():
            t = by_name.get(f"blk.{idx}.{gkey}.weight") or by_name.get(f"blk.{idx}.{gkey}.bias")
            if t is None:
                continue
            target_dt = torch.float32 if (lkey.endswith("_norm") or lkey == "exp_bias") else dtype
            if t.tensor_type == gguf.GGMLQuantizationType.Q4_K:
                out_shape = tuple(int(d) for d in reversed(t.shape))
                raw = torch.from_numpy(t.data.view(np.uint8).copy()).to(device)
                self.w[lkey] = dequant_q4_k_mps(raw, out_shape, dtype=target_dt)
            elif t.tensor_type == gguf.GGMLQuantizationType.Q6_K:
                out_shape = tuple(int(d) for d in reversed(t.shape))
                raw = torch.from_numpy(t.data.view(np.uint8).copy()).to(device)
                self.w[lkey] = dequant_q6_k_mps(raw, out_shape, dtype=target_dt)
            else:
                self.w[lkey] = _deq_to_torch(t, dtype=target_dt).to(device)

        for gkey, lkey in _MAP_EXP.items():
            t = by_name.get(f"blk.{idx}.{gkey}.weight")
            if t is None:
                continue
            out_shape = tuple(int(d) for d in reversed(t.shape))
            raw_cpu = torch.from_numpy(t.data.view(np.uint8).copy())
            self.q_exp[lkey] = (raw_cpu, out_shape, t.tensor_type)

    def _dequant_experts(self, lkey: str, exp_ids: list[int]) -> torch.Tensor:
        raw_cpu, out_shape, qtype = self.q_exp[lkey]
        sub_cpu = raw_cpu[exp_ids].to(self.device)
        sub_shape = (len(exp_ids),) + out_shape[1:]
        if qtype == gguf.GGMLQuantizationType.Q4_K:
            return dequant_q4_k_mps(sub_cpu, sub_shape, dtype=self.dtype)
        if qtype == gguf.GGMLQuantizationType.Q6_K:
            return dequant_q6_k_mps(sub_cpu, sub_shape, dtype=self.dtype)
        raise ValueError(f"Unsupported expert qtype: {qtype}")

    def attn(self, x: torch.Tensor, pos: torch.Tensor, rope_style: str = "normal") -> torch.Tensor:
        squeezed = (x.dim() == 2)
        if squeezed:
            x = x.unsqueeze(0)  # [1, T, D]
        B, T, _ = x.shape
        w = self.w
        xn = rms(x, w["attn_norm"])
        q = rms(xn @ w["q_a"].T, w["q_a_norm"]) @ w["q_b"].T
        q = q.view(B, T, N_HEAD, D_HEAD)
        q_nope, q_pe = q[..., :D_NOPE], rope(q[..., D_NOPE:], pos, rope_style)
        kv = xn @ w["kv_a"].T
        c = rms(kv[..., :KV_RANK], w["kv_a_norm"])            # [B, T, 512]
        k_pe = rope(kv[..., KV_RANK:], pos, rope_style)        # [B, T, 64]
        q_abs = torch.einsum("bthd,hkd->bthk", q_nope, w["k_b"])
        Q = torch.cat([q_abs, q_pe], dim=-1).transpose(1, 2)   # [B, H, T, 576]
        K = torch.cat([c, k_pe], dim=-1).unsqueeze(1)          # [B, 1, T, 576]
        s = torch.matmul(Q, K.transpose(-1, -2)).float() * (1.0 / math.sqrt(D_HEAD))  # [B, H, T, T]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        s = s.masked_fill(~causal, float("-inf"))
        o = torch.matmul(torch.softmax(s, -1).to(c.dtype), c.unsqueeze(1))  # [B, H, T, 512]
        o = torch.einsum("bhtk,hvk->bthv", o, w["v_b"]).reshape(B, T, N_HEAD * D_HEAD)
        out = o @ w["o"].T
        return out.squeeze(0) if squeezed else out

    def ffn(self, x: torch.Tensor, gating: str = "sigmoid") -> torch.Tensor:
        orig_shape = x.shape
        xf = x.reshape(-1, orig_shape[-1])
        w = self.w
        xn = rms(xf, w["ffn_norm"])
        if self.idx < N_DENSE_LEAD:
            out = (F.silu(xn @ w["gate"].T) * (xn @ w["up"].T)) @ w["down"].T
            return out.reshape(orig_shape)

        logits = xn.float() @ w["router"].float().T
        probs = torch.sigmoid(logits) if gating == "sigmoid" else torch.softmax(logits, -1)
        top = torch.topk(probs + w["exp_bias"], N_USED, dim=-1).indices
        wt = probs.gather(-1, top)
        wt = wt / wt.sum(-1, keepdim=True).clamp_min(6.103515625e-5) * EXP_SCALE

        out = torch.zeros_like(xn)
        flat_e = top.reshape(-1)
        flat_w = wt.reshape(-1).to(xn.dtype)
        tok = torch.arange(xn.shape[0], device=xn.device).repeat_interleave(N_USED)

        order = torch.argsort(flat_e, stable=True)
        flat_e_s = flat_e[order]
        tok_s = tok[order]
        wt_s = flat_w[order]
        counts = torch.bincount(flat_e_s, minlength=N_EXPERT).tolist()
        uniq_e = [e for e, c in enumerate(counts) if c > 0]

        g_exps = self._dequant_experts("gate_exps", uniq_e)
        u_exps = self._dequant_experts("up_exps", uniq_e)
        d_exps = self._dequant_experts("down_exps", uniq_e)

        off = 0
        for local_i, e in enumerate(uniq_e):
            cnt = counts[e]
            t_idx = tok_s[off : off + cnt]
            w_slice = wt_s[off : off + cnt, None]
            xs = xn[t_idx]
            h = F.silu(xs @ g_exps[local_i].T) * (xs @ u_exps[local_i].T)
            out.index_add_(0, t_idx, (h @ d_exps[local_i].T) * w_slice)
            off += cnt

        sh = (F.silu(xn @ w["gate_sh"].T) * (xn @ w["up_sh"].T)) @ w["down_sh"].T
        return (out + sh).reshape(orig_shape)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, rope_style: str = "normal", gating: str = "sigmoid") -> torch.Tensor:
        mid = x + self.attn(x, pos, rope_style=rope_style)
        return mid + self.ffn(mid, gating=gating)


class Q4ModelStore:
    """Manages contiguous layer slice [layer_start .. 46] + lm_head cleanly inside 24 GB RAM."""

    def __init__(self, layer_start: int = 16, layer_end: int = 46, load_head: bool = True, model_path: str = MODEL_PATH, device: str = "mps", dtype: torch.dtype = torch.bfloat16):
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.device = device
        self.dtype = dtype

        reader = gguf.GGUFReader(model_path)
        by_name = {t.name: t for t in reader.tensors}

        self.layers = {}
        for idx in range(layer_start, layer_end + 1):
            self.layers[idx] = Q4Layer(idx, by_name, device=device, dtype=dtype)

        if load_head:
            t_on = by_name["output_norm.weight"]
            self.output_norm = _deq_to_torch(t_on, dtype=torch.float32).to(device)
            t_out = by_name["output.weight"]
            self.output_raw_cpu = torch.from_numpy(t_out.data.view(np.uint8).copy())
            self.output_shape = tuple(int(d) for d in reversed(t_out.shape))
            self.output_qtype = t_out.tensor_type
        else:
            self.output_norm = None
            self.output_raw_cpu = None

    def get_output_weight_mps(self) -> torch.Tensor:
        raw_mps = self.output_raw_cpu.to(self.device)
        if self.output_qtype == gguf.GGMLQuantizationType.Q6_K:
            return dequant_q6_k_mps(raw_mps, self.output_shape, dtype=self.dtype)
        if self.output_qtype == gguf.GGMLQuantizationType.Q4_K:
            return dequant_q4_k_mps(raw_mps, self.output_shape, dtype=self.dtype)
        raise ValueError(f"Unsupported output qtype: {self.output_qtype}")

    def lm_logits(self, h_last: torch.Tensor) -> torch.Tensor:
        w_out = self.get_output_weight_mps()
        return (rms(h_last, self.output_norm) @ w_out.T).float()

    def nll_kl_loss(self, h_last: torch.Tensor, ids: torch.Tensor, half: int,
                    top_lp: torch.Tensor = None, top_idx: torch.Tensor = None,
                    kl_weight: float = 0.0, token_slice: int = 128) -> tuple:
        """
        Computes exact NLL (+ optional top-K KL divergence) strictly over [half-1 .. T-2]
        in small token slices so [B, V=154880] never blows unified memory.
        """
        chunk_len = ids.shape[-1]
        h_eval = rms(h_last[:, half - 1 : chunk_len - 1, :], self.output_norm)
        y_eval = ids[:, half:chunk_len]
        t_eval = h_eval.shape[1]
        w_out = self.get_output_weight_mps()

        nll_sum = h_eval.new_zeros((), dtype=torch.float32)
        kl_sum = h_eval.new_zeros((), dtype=torch.float32)
        total_tok = h_eval.shape[0] * t_eval

        for t0 in range(0, t_eval, token_slice):
            t1 = min(t_eval, t0 + token_slice)
            lg = (h_eval[:, t0:t1, :] @ w_out.T).float()
            lp = torch.log_softmax(lg, dim=-1)
            nll_sum = nll_sum - lp.gather(-1, y_eval[:, t0:t1, None]).squeeze(-1).sum()
            if kl_weight > 0.0 and top_lp is not None and top_idx is not None:
                ref_lp = top_lp[:, t0:t1, :].float()
                p_van = torch.exp(ref_lp)
                p_van = p_van / p_van.sum(dim=-1, keepdim=True)
                lp_cur = lp.gather(-1, top_idx[:, t0:t1, :])
                kl_sum = kl_sum + (p_van * (ref_lp - lp_cur)).sum(dim=-1).sum()

        nll = nll_sum / total_tok
        kl = kl_sum / total_tok
        return nll + kl_weight * kl, nll, kl
