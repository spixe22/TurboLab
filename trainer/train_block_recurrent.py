#!/usr/bin/env python3
"""
End-to-end NLL + KL trainer for Iteration 4 True Inter-Layer Block Recurrence (Block [S..E]).
Uses RAM-resident Q4ModelStore with on-the-fly MPS dequantization inside gradient checkpoints.
Matches llama.cpp (deepseek2.cpp) LLAMA_LOOP_BLOCK v4 1-to-1:
  - Pass 0: cached untouched Vanilla h_0 = Block_{S..E}(h_in)
  - Pass r = 1..T-1:
      z = h_{r-1} + br_scale * B_br(A_br(rms(h_{r-1}, attn_norm_S)))
      u = Block_{S..E}(z) with per-layer FFN LoRA (Single-RMS!)
      g = sigmoid(wg . rms(h_{r-1}, ffn_norm_E) + bg)
      h_r = h_{r-1} + tanh(eta_p) * g * (u - h_{r-1})
Exports 0x4C4F4F50 v4 binary adapter and checks SVD contraction bounds.
"""
import argparse
import math
import os
import struct
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, "trainer")
from glm_q4 import Q4ModelStore, rms

DEV, DT = "mps", torch.bfloat16


class BlockRecurrentModel(nn.Module):
    def __init__(self, win_start: int = 20, win_end: int = 35, max_rec_passes: int = 2,
                 rank: int = 16, scale: float = 0.1, init_eta_eff: float = 0.08, arloop: bool = False):
        super().__init__()
        self.win_start = win_start
        self.win_end = win_end
        self.max_rec_passes = max_rec_passes
        self.rank = rank
        self.scale = scale
        self.arloop = arloop

        self.store = Q4ModelStore(layer_start=win_start, layer_end=46, load_head=True, device=DEV, dtype=DT)

        self.etas = nn.ParameterList()
        self.wgs = nn.ParameterList()
        self.bgs = nn.ParameterList()
        self.zetas = nn.ParameterList()
        self.wds = nn.ParameterList()
        self.bds = nn.ParameterList()
        self.br_As = nn.ParameterList()
        self.br_Bs = nn.ParameterList()
        self.layer_As = nn.ParameterDict()
        self.layer_Bs = nn.ParameterDict()

        for p in range(max_rec_passes):
            eta_init = math.atanh(min(0.9, 2.0 * init_eta_eff)) if p == 0 else 0.0
            self.etas.append(nn.Parameter(torch.tensor(eta_init, device=DEV, dtype=torch.float32)))
            self.wgs.append(nn.Parameter(torch.zeros(2048, device=DEV, dtype=torch.float32)))
            self.bgs.append(nn.Parameter(torch.tensor(0.0, device=DEV, dtype=torch.float32)))
            self.zetas.append(nn.Parameter(torch.tensor(0.0, device=DEV, dtype=torch.float32, requires_grad=arloop)))
            self.wds.append(nn.Parameter(torch.zeros(2048, device=DEV, dtype=torch.float32), requires_grad=arloop))
            self.bds.append(nn.Parameter(torch.tensor(0.0, device=DEV, dtype=torch.float32), requires_grad=arloop))
            self.br_As.append(nn.Parameter(torch.randn(rank, 2048, device=DEV, dtype=DT) * 0.02))
            self.br_Bs.append(nn.Parameter(torch.zeros(2048, rank, device=DEV, dtype=DT)))
            for il in range(win_start, win_end + 1):
                self.layer_As[f"p{p}_l{il}"] = nn.Parameter(torch.randn(rank, 2048, device=DEV, dtype=DT) * 0.02)
                self.layer_Bs[f"p{p}_l{il}"] = nn.Parameter(torch.zeros(2048, rank, device=DEV, dtype=DT))

    def _run_block_pass(self, h_prev: torch.Tensor, h0: torch.Tensor, pos: torch.Tensor, p: int, r: int):
        L_start = self.store.layers[self.win_start]
        L_end = self.store.layers[self.win_end]

        def bridge_fn(x, a, b):
            bn = rms(x, L_start.w["attn_norm"])
            return x + self.scale * ((bn @ a.T) @ b.T)

        u = torch.utils.checkpoint.checkpoint(bridge_fn, h_prev, self.br_As[p], self.br_Bs[p], use_reentrant=False)

        for il in range(self.win_start, self.win_end + 1):
            layer = self.store.layers[il]
            A_l = self.layer_As[f"p{p}_l{il}"]
            B_l = self.layer_Bs[f"p{p}_l{il}"]

            def run_layer(x, a, b, L=layer):
                mid = x + L.attn(x, pos, rope_style="normal")
                fnorm = rms(mid, L.w["ffn_norm"])
                ffn_out = L.ffn(mid, gating="sigmoid") + self.scale * ((fnorm @ a.T) @ b.T)
                return mid + ffn_out

            u = torch.utils.checkpoint.checkpoint(run_layer, u, A_l, B_l, use_reentrant=False)

        e_norm = rms(h_prev, L_end.w["ffn_norm"])
        g_tok = torch.sigmoid(e_norm.float() @ self.wgs[p] + self.bgs[p])
        eta_val = torch.tanh(self.etas[p])
        step = eta_val.to(h_prev.dtype) * g_tok.to(h_prev.dtype).unsqueeze(-1) * (u - h_prev)
        if self.arloop and r >= 1:
            d_tok = torch.sigmoid(e_norm.float() @ self.wds[p] + self.bds[p])
            anc_step = torch.tanh(self.zetas[p]).to(h_prev.dtype) * d_tok.to(h_prev.dtype).unsqueeze(-1) * (h0 - h_prev)
            return h_prev + step + anc_step, g_tok.mean(), g_tok.std()
        return h_prev + step, g_tok.mean(), g_tok.std()

    def forward_loss(self, h0: torch.Tensor, ids: torch.Tensor, top_lp: torch.Tensor, top_idx: torch.Tensor,
                     pos: torch.Tensor, half: int, n_rec_passes: int = 1, kl_weight: float = 0.25):
        cur = h0
        g_means, g_stds = [], []
        for r in range(n_rec_passes):
            p = min(r, self.max_rec_passes - 1)
            cur, gm, gs = self._run_block_pass(cur, h0, pos, p, r)
            g_means.append(gm)
            g_stds.append(gs)

        for il in range(self.win_end + 1, 47):
            layer = self.store.layers[il]
            cur = torch.utils.checkpoint.checkpoint(lambda x, L=layer: L.forward(x, pos), cur, use_reentrant=False)

        total_loss, nll, kl = torch.utils.checkpoint.checkpoint(
            lambda x: self.store.nll_kl_loss(x, ids, half, top_lp=top_lp, top_idx=top_idx, kl_weight=kl_weight),
            cur, use_reentrant=False,
        )
        gm_t = torch.stack(g_means).mean() if g_means else torch.tensor(0.0, device=DEV)
        gs_t = torch.stack(g_stds).mean() if g_stds else torch.tensor(0.0, device=DEV)
        return total_loss, nll, kl, gm_t, gs_t


def eval_validation(model: BlockRecurrentModel, val_data: dict, depths=(1, 2), batch_size: int = 4, kl_weight: float = 0.25):
    model.eval()
    n_chunks = val_data["n_chunks"]
    chunk_len = val_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)
    van_nll = val_data["vanilla_nll"]

    results = {}
    with torch.no_grad():
        for n_rec in depths:
            nlls, kls, gms, gss = [], [], [], []
            for b0 in range(0, n_chunks, batch_size):
                b1 = min(n_chunks, b0 + batch_size)
                h0 = torch.stack(val_data["h_end_vanilla"][b0:b1], dim=0).to(DEV, DT)
                ids = torch.stack(val_data["ids"][b0:b1], dim=0).to(DEV)
                top_lp = torch.stack(val_data["vanilla_top_lp"][b0:b1], dim=0).to(DEV)
                top_idx = torch.stack(val_data["vanilla_top_idx"][b0:b1], dim=0).to(DEV)

                cur = h0
                b_gm, b_gs = [], []
                for r in range(n_rec):
                    p = min(r, model.max_rec_passes - 1)
                    L_start = model.store.layers[model.win_start]
                    L_end = model.store.layers[model.win_end]
                    bn = rms(cur, L_start.w["attn_norm"])
                    u = cur + model.scale * ((bn @ model.br_As[p].T) @ model.br_Bs[p].T)
                    for il in range(model.win_start, model.win_end + 1):
                        L = model.store.layers[il]
                        mid = u + L.attn(u, pos, rope_style="normal")
                        fnorm = rms(mid, L.w["ffn_norm"])
                        ffn_out = L.ffn(mid, gating="sigmoid") + model.scale * ((fnorm @ model.layer_As[f"p{p}_l{il}"].T) @ model.layer_Bs[f"p{p}_l{il}"].T)
                        u = mid + ffn_out
                    e_norm = rms(cur, L_end.w["ffn_norm"])
                    g_tok = torch.sigmoid(e_norm.float() @ model.wgs[p] + model.bgs[p])
                    eta_val = torch.tanh(model.etas[p])
                    step = eta_val.to(cur.dtype) * g_tok.to(cur.dtype).unsqueeze(-1) * (u - cur)
                    if model.arloop and r >= 1:
                        d_tok = torch.sigmoid(e_norm.float() @ model.wds[p] + model.bds[p])
                        anc = torch.tanh(model.zetas[p]).to(cur.dtype) * d_tok.to(cur.dtype).unsqueeze(-1) * (h0 - cur)
                        cur = cur + step + anc
                    else:
                        cur = cur + step
                    b_gm.append(g_tok.mean().item())
                    b_gs.append(g_tok.std().item())

                for il in range(model.win_end + 1, 47):
                    cur = model.store.layers[il].forward(cur, pos)
                _, nll_v, kl_v = model.store.nll_kl_loss(cur, ids, half, top_lp=top_lp, top_idx=top_idx, kl_weight=kl_weight)
                w = b1 - b0
                nlls.append((nll_v.item(), w))
                kls.append((kl_v.item(), w))
                gms.append((sum(b_gm) / len(b_gm)) if b_gm else 0.0)
                gss.append((sum(b_gs) / len(b_gs)) if b_gs else 0.0)
            tot_w = sum(w for _, w in nlls)
            mean_nll = sum(v * w for v, w in nlls) / tot_w
            mean_kl = sum(v * w for v, w in kls) / tot_w
            results[n_rec] = (mean_nll, mean_nll - van_nll, mean_kl, sum(gms) / len(gms), sum(gss) / len(gss))
    return results


def load_block_binary(model: BlockRecurrentModel, in_path: str):
    if not os.path.exists(in_path):
        print(f"[resume] {in_path} not found.")
        return False
    import numpy as np
    with open(in_path, "rb") as f:
        magic, ver, bstart, bend, npasses, dmodel, rank = struct.unpack("IIIIIII", f.read(28))
        assert magic == 0x4C4F4F50 and ver in (4, 5), f"Unexpected header magic={hex(magic)} ver={ver}"
        for p in range(npasses):
            if ver == 4:
                eta_v, bg_v, br_scale = struct.unpack("fff", f.read(12))
                zeta_v, bd_v = 0.0, 0.0
            else:
                eta_v, bg_v, br_scale, zeta_v, bd_v = struct.unpack("fffff", f.read(20))
            br_a = np.frombuffer(f.read(rank * dmodel * 4), dtype=np.float32).reshape(rank, dmodel).copy()
            br_b = np.frombuffer(f.read(dmodel * rank * 4), dtype=np.float32).reshape(dmodel, rank).copy()
            wg = np.frombuffer(f.read(dmodel * 4), dtype=np.float32).copy()
            wd = np.frombuffer(f.read(dmodel * 4), dtype=np.float32).copy() if ver == 5 else None
            if p < model.max_rec_passes:
                with torch.no_grad():
                    model.etas[p].fill_(eta_v)
                    model.bgs[p].fill_(bg_v)
                    model.br_As[p].copy_(torch.from_numpy(br_a).to(DEV, DT))
                    model.br_Bs[p].copy_(torch.from_numpy(br_b).to(DEV, DT))
                    model.wgs[p].copy_(torch.from_numpy(wg).to(DEV))
                    if ver == 5 and wd is not None:
                        model.zetas[p].fill_(zeta_v)
                        model.bds[p].fill_(bd_v)
                        model.wds[p].copy_(torch.from_numpy(wd).to(DEV))
            for il in range(bstart, bend + 1):
                l_scale = struct.unpack("f", f.read(4))[0]
                la = np.frombuffer(f.read(rank * dmodel * 4), dtype=np.float32).reshape(rank, dmodel).copy()
                lb = np.frombuffer(f.read(dmodel * rank * 4), dtype=np.float32).reshape(dmodel, rank).copy()
                if p < model.max_rec_passes and f"p{p}_l{il}" in model.layer_As:
                    with torch.no_grad():
                        model.layer_As[f"p{p}_l{il}"].copy_(torch.from_numpy(la).to(DEV, DT))
                        model.layer_Bs[f"p{p}_l{il}"].copy_(torch.from_numpy(lb).to(DEV, DT))
    print(f"[resume] Loaded v{ver} block adapter ({bstart}..{bend}, {npasses} passes) from {in_path}")
    return True


def export_v4_binary(model: BlockRecurrentModel, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d_model = 2048
    ver = 5 if model.arloop else 4
    with open(out_path, "wb") as f:
        f.write(struct.pack("IIIIIII", 0x4C4F4F50, ver, model.win_start, model.win_end, model.max_rec_passes, d_model, model.rank))
        for p in range(model.max_rec_passes):
            eta_v = float(model.etas[p].detach().cpu().item())
            bg_v = float(model.bgs[p].detach().cpu().item())
            if ver == 5:
                zeta_v = float(model.zetas[p].detach().cpu().item())
                bd_v = float(model.bds[p].detach().cpu().item())
                f.write(struct.pack("fffff", eta_v, bg_v, model.scale, zeta_v, bd_v))
            else:
                f.write(struct.pack("fff", eta_v, bg_v, model.scale))
            f.write(model.br_As[p].detach().cpu().float().numpy().tobytes())
            f.write(model.br_Bs[p].detach().cpu().float().numpy().tobytes())
            f.write(model.wgs[p].detach().cpu().float().numpy().tobytes())
            if ver == 5:
                f.write(model.wds[p].detach().cpu().float().numpy().tobytes())
            for il in range(model.win_start, model.win_end + 1):
                f.write(struct.pack("f", model.scale))
                f.write(model.layer_As[f"p{p}_l{il}"].detach().cpu().float().numpy().tobytes())
                f.write(model.layer_Bs[f"p{p}_l{il}"].detach().cpu().float().numpy().tobytes())
    sz = os.path.getsize(out_path)
    print(f"[export] Saved v{ver} block adapter ({model.win_start}..{model.win_end}, {model.max_rec_passes} passes) to {out_path} ({sz/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="results/stage0/cache_block_20_35")
    ap.add_argument("--out-bin", default="results/stage0/lora_block_20_35_v4.bin")
    ap.add_argument("--max-rec-passes", type=int, default=2, help="Number of recurrent block passes (2 => T=1,2,3)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--init-eta-eff", type=float, default=0.08)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--train-limit", type=int, default=0, help="Optional cap on training chunks (0 = all)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-eta", type=float, default=5e-3)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--gate-sparsity", type=float, default=0.001)
    ap.add_argument("--reg-weight", type=float, default=1e-3)
    ap.add_argument("--arloop", action="store_true", help="Enable ARLoop sliding-window depth anchor mixing (exports v5)")
    ap.add_argument("--resume", type=str, default="", help="Optional v4/v5 binary to warm-start from")
    ap.add_argument("--boost-eta1", type=float, default=0.0, help="Optional minimum eta[1] for T=3 exploration")
    a = ap.parse_args()

    val_data = torch.load(os.path.join(a.cache_dir, "val_cached.pt"), map_location="cpu")
    train_data = torch.load(os.path.join(a.cache_dir, "train_cached.pt"), map_location="cpu")
    win_start = val_data["win_start"]
    win_end = val_data["win_end"]
    chunk_len = train_data["chunk_len"]
    half = chunk_len // 2
    pos = torch.arange(chunk_len, device=DEV)

    model = BlockRecurrentModel(
        win_start=win_start, win_end=win_end, max_rec_passes=a.max_rec_passes,
        rank=a.rank, scale=a.scale, init_eta_eff=a.init_eta_eff, arloop=a.arloop,
    )
    if a.resume:
        load_block_binary(model, a.resume)
    if a.boost_eta1 > 0.0 and model.max_rec_passes > 1:
        with torch.no_grad():
            if model.etas[1].item() < a.boost_eta1:
                model.etas[1].fill_(a.boost_eta1)

    import gc
    depths = tuple(range(1, a.max_rec_passes + 1))
    van_eval = eval_validation(model, val_data, depths=(0,), batch_size=a.batch_size, kl_weight=a.kl_weight)
    true_van_nll = van_eval[0][0]
    val_data["vanilla_nll"] = true_van_nll
    print(f"\n--- Initial Validation (Epoch 0, True Vanilla Val NLL={true_van_nll:.5f}) ---")
    val0 = eval_validation(model, val_data, depths=depths, batch_size=a.batch_size, kl_weight=a.kl_weight)
    for nr, (nll_v, dnll, kl_v, gm, gs) in val0.items():
        eta_e = math.tanh(model.etas[nr - 1].item()) * gm
        print(f"  T={nr+1} (rec={nr}): Val NLL={nll_v:.5f} (dNLL={dnll:+.5f}), KL={kl_v:.5f}, gate={gm:.3f}±{gs:.3f}, eff_eta={eta_e:.4f}")
    gc.collect()
    torch.mps.empty_cache()

    best_score = sum(v[1] for v in val0.values()) / len(val0)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "store." not in k}
    export_v4_binary(model, a.out_bin)

    lora_params = list(model.br_As) + list(model.br_Bs) + list(model.layer_As.values()) + list(model.layer_Bs.values())
    gate_params = list(model.wgs) + list(model.bgs) + (list(model.wds) + list(model.bds) if a.arloop else [])
    eta_params = list(model.etas) + (list(model.zetas) if a.arloop else [])

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": a.lr, "weight_decay": a.reg_weight},
        {"params": gate_params, "lr": a.lr * 3.0, "weight_decay": 0.0},
        {"params": eta_params, "lr": a.lr_eta, "weight_decay": 0.0},
    ])
    n_train = min(a.train_limit, train_data["n_chunks"]) if a.train_limit > 0 else train_data["n_chunks"]
    n_steps_ep = (n_train + a.batch_size - 1) // a.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs * n_steps_ep, eta_min=a.lr * 0.1)

    print(f"\n--- Training Block [{win_start}..{win_end}] v4 (max_rec={a.max_rec_passes}, {n_train} chunks, B={a.batch_size}, {a.epochs} epochs) ---")
    for ep in range(1, a.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_train).tolist()
        for s_idx, b0 in enumerate(range(0, n_train, a.batch_size)):
            t_s = time.time()
            batch_ids = perm[b0 : b0 + a.batch_size]
            h0 = torch.stack([train_data["h_end_vanilla"][i] for i in batch_ids], dim=0).to(DEV, DT)
            ids = torch.stack([train_data["ids"][i] for i in batch_ids], dim=0).to(DEV)
            top_lp = torch.stack([train_data["vanilla_top_lp"][i] for i in batch_ids], dim=0).to(DEV)
            top_idx = torch.stack([train_data["vanilla_top_idx"][i] for i in batch_ids], dim=0).to(DEV)

            n_rec = int(torch.randint(1, a.max_rec_passes + 1, (1,)).item())
            optimizer.zero_grad()
            loss, nll_v, kl_v, gm, gs = model.forward_loss(
                h0, ids, top_lp, top_idx, pos, half, n_rec_passes=n_rec, kl_weight=a.kl_weight
            )
            tot = loss + a.gate_sparsity * gm
            tot.backward()
            all_p = lora_params + gate_params + eta_params
            gnorm = nn.utils.clip_grad_norm_(all_p, max_norm=1.0).item()
            if math.isfinite(gnorm) and gnorm < 500.0:
                optimizer.step()
            else:
                print(f"  [warn] skipping step due to extreme/nonfinite grad_norm={gnorm}")
                optimizer.zero_grad()
            scheduler.step()
            del h0, ids, top_lp, top_idx, loss, tot
            gc.collect()
            torch.mps.empty_cache()

            etas_s = ",".join(f"{math.tanh(e.item()):.3f}" for e in model.etas)
            print(f"Ep {ep}/{a.epochs} Step {s_idx+1}/{n_steps_ep} [T={n_rec+1}] | NLL={nll_v.item():.4f} KL={kl_v.item():.4f} | tanh(eta)=[{etas_s}] | g={gm.item():.3f}±{gs.item():.3f} | |g|={gnorm:.3f} | {time.time()-t_s:.1f}s")

        val_res = eval_validation(model, val_data, depths=depths, batch_size=a.batch_size, kl_weight=a.kl_weight)
        mean_dnll = sum(v[1] for v in val_res.values()) / len(val_res)
        summary = " | ".join(f"T={nr+1}: dNLL={dn:+.5f}(KL={kv:.4f},g={gm:.2f}±{gs:.2f})" for nr, (_, dn, kv, gm, gs) in val_res.items())
        print(f"\n>>> Epoch {ep} Val ({summary}) -> Mean dNLL={mean_dnll:+.5f} ({time.time()-t_ep:.1f}s)\n")
        if mean_dnll <= best_score:
            best_score = mean_dnll
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "store." not in k}
            export_v4_binary(model, a.out_bin)
        gc.collect()
        torch.mps.empty_cache()

    cur_sd = model.state_dict()
    cur_sd.update(best_state)
    model.load_state_dict(cur_sd, strict=False)
    export_v4_binary(model, a.out_bin)

    print("\n--- SVD Contraction Audit ---")
    for p in range(a.max_rec_passes):
        eff = abs(math.tanh(model.etas[p].item()))
        _, sb, _ = torch.linalg.svd(model.br_Bs[p].detach().float().cpu())
        _, sa, _ = torch.linalg.svd(model.br_As[p].detach().float().cpu())
        max_spec = max(
            (a.scale * torch.linalg.svdvals(model.layer_Bs[f"p{p}_l{il}"].detach().float().cpu())[0]
             * torch.linalg.svdvals(model.layer_As[f"p{p}_l{il}"].detach().float().cpu())[0]).item()
            for il in range(win_start, win_end + 1)
        )
        print(f"  Pass {p} (|tanh(eta)|={eff:.4f}): bridge scale*||BA||={a.scale*(sb[0]*sa[0]).item():.5f}, max layer scale*||BA||={max_spec:.5f}")


if __name__ == "__main__":
    main()
