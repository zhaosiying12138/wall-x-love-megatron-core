"""Experiment 5: Real WallOssMcore Heavy-Tailed Gradient Zeroing (>90% Dead Zone),
Stateful AdamW vs Muon Update Cosine Collapse, Fake-Rescue Trap,
Error Feedback (200 steps), and 1/K SR Bias-Variance Sweep.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    E2M1_MAX,
    compute_grad_zeroing_and_adamw_muon_cosine,
    nvfp4_quantize_1d,
    nvfp4_quantize_with_rht,
    pack_batch_pad32,
    quantize_e2m1_sr,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    cleanup_cuda,
    load_walloss_data,
    make_crn_batches,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp5_gradient_zeroing_outliers.json")

MONITORED_MODULES = [
    "visual.blocks.0.qkv",
    "visual.blocks.0.mlp.linear_fc1",
    "visual.blocks.3.mlp.linear_fc2",
    "visual.merger_fc1",
    "layers.0.p_qkv",
    "layers.0.p_mlp.linear_fc1",
    "layers.2.p_mlp.linear_fc2",
    "layers.0.a_qkv",
    "layers.0.a_mlp.linear_fc2",
    "action_preprocessor.w1",
    "action_preprocessor.w2",
    "action_preprocessor.action_proj_back",
]


def _eval_tensor_zeroing_all_groups(
    g: torch.Tensor,
    adam_m: torch.Tensor | None = None,
    adam_v: torch.Tensor | None = None,
    muon_m: torch.Tensor | None = None,
) -> dict:
    """Measure zeroing at G=16, 32, 64 and AdamW/Muon update cosine at G=16."""
    g_gpu = g.cuda()
    q16 = nvfp4_quantize_1d(g_gpu, block_size=16, stochastic_rounding=False)
    q32 = nvfp4_quantize_1d(g_gpu, block_size=32, stochastic_rounding=False)
    q64 = nvfp4_quantize_1d(g_gpu, block_size=64, stochastic_rounding=False)

    s16 = compute_grad_zeroing_and_adamw_muon_cosine(
        g_gpu,
        q16,
        adam_m=adam_m.cuda() if adam_m is not None else None,
        adam_v=adam_v.cuda() if adam_v is not None else None,
        muon_m=muon_m.cuda() if muon_m is not None else None,
    )
    s32 = compute_grad_zeroing_and_adamw_muon_cosine(g_gpu, q32)
    s64 = compute_grad_zeroing_and_adamw_muon_cosine(g_gpu, q64)
    s16["p_newzero_g16"] = s16.pop("p_newzero")
    s16["p_newzero_g32"] = s32["p_newzero"]
    s16["p_newzero_g64"] = s64["p_newzero"]
    return s16


def run_part_a(seed: int = 20261211) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Train WallOssMcore 100 steps on LIBERO-10 and capture real D, G_X, G_W telemetry at steps 1, 20, 50, 100."""
    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    _, train_it = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    model, _, _ = build_walloss_model(data)
    tok = data["tok"]
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, betas=(0.9, 0.95), weight_decay=1e-8)

    # Maintain shadow Muon momentum for monitored 2D weights
    muon_m_buf: Dict[str, torch.Tensor] = {}
    capture_steps = {1, 20, 50, 100}
    telemetry = {}
    captured_outliers: Dict[str, torch.Tensor] = {}

    for step in range(1, 101):
        try:
            raw_b = next(train_it)
        except StopIteration:
            data["bundle"].set_epoch(0)
            train_it = iter(data["bundle"].train_loader)
            raw_b = next(train_it)

        pb = pack_batch_pad32(raw_b, tok, device="cuda", pad_prefix=True, pad_action=False)
        opt.zero_grad(set_to_none=True)

        d_cap: Dict[str, torch.Tensor] = {}
        gx_cap: Dict[str, torch.Tensor] = {}
        hooks = []
        if step in capture_steps:
            for name in MONITORED_MODULES:
                mod = model.get_submodule(name)

                def mk_bwd(nm):
                    def _bh(_m, grad_inp, grad_out):
                        if grad_out and grad_out[0] is not None:
                            d_cap[nm] = grad_out[0].detach().reshape(-1, grad_out[0].shape[-1]).cpu()
                        if grad_inp and grad_inp[0] is not None:
                            gx_cap[nm] = grad_inp[0].detach().reshape(-1, grad_inp[0].shape[-1]).cpu()
                    return _bh

                hooks.append(mod.register_full_backward_hook(mk_bwd(name)))

        torch.manual_seed(seed + 7000 + step)
        torch.cuda.manual_seed_all(seed + 7000 + step)
        out = model(pb)
        out["loss"].backward()

        for h in hooks:
            h.remove()

        # Update shadow Muon momentum and capture telemetry at selected steps
        if step in capture_steps:
            step_rec = {}
            for name in MONITORED_MODULES:
                mod = model.get_submodule(name)
                p = mod.weight
                if p.grad is None:
                    continue
                gw = p.grad.detach().cpu()
                st = opt.state.get(p, {})
                am = st.get("exp_avg")
                av = st.get("exp_avg_sq")
                mm = muon_m_buf.get(name)

                gw_stats = _eval_tensor_zeroing_all_groups(gw, adam_m=am, adam_v=av, muon_m=mm)
                d_stats = _eval_tensor_zeroing_all_groups(d_cap[name]) if name in d_cap else None
                gx_stats = _eval_tensor_zeroing_all_groups(gx_cap[name]) if name in gx_cap else None
                step_rec[name] = {
                    "G_W": gw_stats,
                    "D": d_stats,
                    "G_X": gx_stats,
                }
                if step == 50 and name in ("layers.0.a_mlp.linear_fc2", "layers.0.p_qkv", "action_preprocessor.w1"):
                    captured_outliers[f"{name}__GW"] = gw.clone()
                    if name in d_cap:
                        captured_outliers[f"{name}__D"] = d_cap[name].clone()

            telemetry[str(step)] = step_rec
            print(
                f"[exp5A] step={step:3d} a_mlp.fc2 G_W p_nz16={step_rec['layers.0.a_mlp.linear_fc2']['G_W']['p_newzero_g16']:.3f} "
                f"D p_nz16={step_rec['layers.0.a_mlp.linear_fc2']['D']['p_newzero_g16']:.3f} "
                f"adam_cos={step_rec['layers.0.a_mlp.linear_fc2']['G_W']['adamw_update_cosine']:.3f}",
                flush=True,
            )

        # Update shadow Muon momentum for next step
        for name in MONITORED_MODULES:
            p = model.get_submodule(name).weight
            if p.grad is not None and p.grad.ndim == 2:
                g_cur = p.grad.detach().float().cpu()
                if name not in muon_m_buf:
                    muon_m_buf[name] = g_cur.clone()
                else:
                    muon_m_buf[name].mul_(0.95).add_(g_cur)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Analytic 16-dim / 32-dim / 64-dim counterexample + loss-scale invariance verification
    analytic = {}
    for gdim in (16, 32, 64):
        vec = torch.full((1, gdim), 1e-3, device="cuda", dtype=torch.float32)
        vec[0, 0] = 1.0
        q_vec = nvfp4_quantize_1d(vec, block_size=gdim, stochastic_rounding=False)
        st_vec = compute_grad_zeroing_and_adamw_muon_cosine(vec, q_vec)
        # Scale by 1024x to demonstrate loss-scaling invariance
        q_scaled = nvfp4_quantize_1d(vec * 1024.0, block_size=gdim, stochastic_rounding=False) / 1024.0
        st_scaled = compute_grad_zeroing_and_adamw_muon_cosine(vec, q_scaled)
        analytic[f"g{gdim}"] = {
            **st_vec,
            "theoretical_p_newzero": (gdim - 1) / float(gdim),
            "theoretical_adamw_cos": 1.0 / math.sqrt(float(gdim)),
            "loss_scaled_1024x_p_newzero": st_scaled["p_newzero"],
        }

    cleanup_cuda(opt, model, data)
    return {"telemetry_by_step": telemetry, "analytic_deadzone": analytic}, captured_outliers


def run_part_b(captured_outliers: Dict[str, torch.Tensor], seed: int = 20261211) -> dict:
    """Compare RHT, SR, 200-step Error Feedback, and 1/K SR bias-variance on captured + stress gradients."""
    device = "cuda"
    torch.manual_seed(seed)

    def eval_remedies(g_tensor: torch.Tensor) -> dict:
        g = g_tensor.to(device=device, dtype=torch.float32)
        # Ensure 2D with cols >= 64 (pad cols if < 64)
        if g.ndim == 1:
            g = g.unsqueeze(0)
        pad_c = (-g.shape[-1]) % 64
        if pad_c:
            g = F.pad(g, (0, pad_c))

        res = {}
        # 1) Direct RTN
        q_rtn = nvfp4_quantize_1d(g, block_size=16, stochastic_rounding=False)
        res["direct_rtn"] = compute_grad_zeroing_and_adamw_muon_cosine(g, q_rtn)

        # 2) RHT-16 + RTN (measure BOTH rotated-code p_newzero AND decoded-space p_newzero!)
        q_r16_code = nvfp4_quantize_with_rht(g, block_size=16, rht_group=16, random_rht=True, stochastic_rounding=False, decode=False)
        q_r16_dec = nvfp4_quantize_with_rht(g, block_size=16, rht_group=16, random_rht=True, stochastic_rounding=False, decode=True)
        m_r16 = compute_grad_zeroing_and_adamw_muon_cosine(g, q_r16_dec)
        m_r16["rotated_code_zero_rate"] = float((q_r16_code == 0.0).float().mean().item())
        res["rht16_rtn"] = m_r16

        # 3) RHT-64 + RTN
        q_r64_code = nvfp4_quantize_with_rht(g, block_size=16, rht_group=64, random_rht=True, stochastic_rounding=False, decode=False)
        q_r64_dec = nvfp4_quantize_with_rht(g, block_size=16, rht_group=64, random_rht=True, stochastic_rounding=False, decode=True)
        m_r64 = compute_grad_zeroing_and_adamw_muon_cosine(g, q_r64_dec)
        m_r64["rotated_code_zero_rate"] = float((q_r64_code == 0.0).float().mean().item())
        res["rht64_rtn"] = m_r64

        # 4) Direct SR (single sample)
        q_sr = nvfp4_quantize_1d(g, block_size=16, stochastic_rounding=True)
        res["direct_sr"] = compute_grad_zeroing_and_adamw_muon_cosine(g, q_sr)

        # 5) RHT-16 + SR (single sample)
        q_r16_sr = nvfp4_quantize_with_rht(g, block_size=16, rht_group=16, random_rht=True, stochastic_rounding=True, decode=True)
        res["rht16_sr"] = compute_grad_zeroing_and_adamw_muon_cosine(g, q_r16_sr)
        return res

    # A) Stress tests: 40:1 vs 1000:1 (exposing rotated-code vs decoded-space fake rescue)
    stress_40 = torch.full((64, 64), 0.025, device=device)
    stress_40[:, 0] = 1.0
    stress_1000 = torch.full((64, 64), 0.001, device=device)
    stress_1000[:, 0] = 1.0

    remedies = {
        "stress_40_to_1": eval_remedies(stress_40),
        "stress_1000_to_1": eval_remedies(stress_1000),
    }
    for k, tens in captured_outliers.items():
        # Subsample rows if huge so it stays fast
        t_sub = tens[:256] if tens.shape[0] > 256 else tens
        remedies[f"walloss_{k}"] = eval_remedies(t_sub)

    # B) 200-step Error Feedback (EF) on G_W (both 1000:1 stress & real captured WallOss G_W)
    ef_results = {}
    for label, g_base in [
        ("stress_1000_to_1", stress_1000),
        ("walloss_a_mlp_fc2_GW", captured_outliers.get("layers.0.a_mlp.linear_fc2__GW", stress_1000)[:256].to(device)),
    ]:
        g_base = g_base.float()
        pad_c = (-g_base.shape[-1]) % 16
        if pad_c:
            g_base = F.pad(g_base, (0, pad_c))
        eta = 1.0
        n_steps = 200
        # Naive RTN (no EF) vs RTN + EF
        acc_true = torch.zeros_like(g_base)
        acc_naive = torch.zeros_like(g_base)
        acc_ef = torch.zeros_like(g_base)
        err_buf = torch.zeros_like(g_base)
        rng_ef = torch.Generator(device=device).manual_seed(seed + 31)
        traj_ef = []

        for st in range(1, n_steps + 1):
            # Mild step-to-step fluctuation around underlying heavy-tailed G_W
            g_t = g_base * (1.0 + 0.05 * torch.randn(g_base.shape, generator=rng_ef, device=device))
            acc_true += eta * g_t
            acc_naive += nvfp4_quantize_1d(eta * g_t, block_size=16, stochastic_rounding=False)
            p_t = eta * g_t + err_buf
            u_t = nvfp4_quantize_1d(p_t, block_size=16, stochastic_rounding=False)
            err_buf = p_t - u_t
            acc_ef += u_t

            if st in (1, 10, 50, 100, 150, 200):
                weak_mask = g_base.abs() < (g_base.abs().max(dim=-1, keepdim=True)[0] / 24.0)
                if weak_mask.any():
                    w_true = acc_true[weak_mask]
                    w_naive_err = float((acc_naive[weak_mask] - w_true).norm().item() / max(float(w_true.norm().item()), 1e-12))
                    w_ef_err = float((acc_ef[weak_mask] - w_true).norm().item() / max(float(w_true.norm().item()), 1e-12))
                else:
                    w_naive_err = 0.0
                    w_ef_err = 0.0
                cos_naive = float(F.cosine_similarity(acc_naive.reshape(1, -1), acc_true.reshape(1, -1)).item())
                cos_ef = float(F.cosine_similarity(acc_ef.reshape(1, -1), acc_true.reshape(1, -1)).item())
                traj_ef.append(
                    {
                        "step": st,
                        "weak_coord_rel_err_naive": w_naive_err,
                        "weak_coord_rel_err_ef": w_ef_err,
                        "cumulative_cos_naive": cos_naive,
                        "cumulative_cos_ef": cos_ef,
                    }
                )
        ef_results[label] = {"steps": n_steps, "trajectory": traj_ef}

    # C) 1/K SR Bias-Variance Sweep on captured WallOss outlier G_W (K = 1..256)
    g_sweep = captured_outliers.get("layers.0.a_mlp.linear_fc2__GW", stress_40)[:256].to(device).float()
    pad_s = (-g_sweep.shape[-1]) % 16
    if pad_s:
        g_sweep = F.pad(g_sweep, (0, pad_s))
    gb = g_sweep.view(-1, g_sweep.shape[-1] // 16, 16)
    pure_scale = gb.abs().amax(dim=-1, keepdim=True) / E2M1_MAX
    g_scaled = torch.where(pure_scale > 0, gb / pure_scale, torch.zeros_like(gb))
    # Biased/clipped comparator (90% clipped block scale -> systematic shrinkage bias)
    clipped_scale = pure_scale * 0.85
    g_clipped_scaled = torch.where(clipped_scale > 0, gb / clipped_scale, torch.zeros_like(gb))

    k_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    sr_sweep = {"unbiased_sr": {}, "two_level_nvfp4_sr": {}, "clipped_biased_sr": {}}
    n_rep = 6
    for k in k_values:
        e_u, e_n, e_c = [], [], []
        for _ in range(n_rep):
            au = torch.zeros_like(g_sweep)
            an = torch.zeros_like(g_sweep)
            ac = torch.zeros_like(g_sweep)
            for _ in range(k):
                au += (quantize_e2m1_sr(g_scaled) * pure_scale).view_as(g_sweep)
                an += nvfp4_quantize_1d(g_sweep, block_size=16, stochastic_rounding=True)
                ac += (quantize_e2m1_sr(g_clipped_scaled) * clipped_scale).view_as(g_sweep)
            e_u.append(float((au / float(k) - g_sweep).pow(2).mean().item()))
            e_n.append(float((an / float(k) - g_sweep).pow(2).mean().item()))
            e_c.append(float((ac / float(k) - g_sweep).pow(2).mean().item()))
        sr_sweep["unbiased_sr"][str(k)] = float(np.mean(e_u))
        sr_sweep["two_level_nvfp4_sr"][str(k)] = float(np.mean(e_n))
        sr_sweep["clipped_biased_sr"][str(k)] = float(np.mean(e_c))

    ks_log = np.log(np.array(k_values, dtype=np.float64))
    sr_sweep["unbiased_sr_slope"] = float(
        np.polyfit(ks_log, np.log(np.array([sr_sweep["unbiased_sr"][str(k)] for k in k_values])), 1)[0]
    )
    sr_sweep["clipped_biased_sr_slope"] = float(
        np.polyfit(ks_log, np.log(np.array([sr_sweep["clipped_biased_sr"][str(k)] for k in k_values])), 1)[0]
    )

    return {"remedies_comparison": remedies, "error_feedback_200step": ef_results, "sr_1_over_k_sweep": sr_sweep}


def run_exp5(seed: int = 20261211) -> dict:
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    part_a, captured = run_part_a(seed=seed)
    part_b = run_part_b(captured, seed=seed)

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_sec": float(time.time() - t0),
        },
        "part_a_walloss_telemetry": part_a,
        "part_b_remedies_ef_sr": part_b,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    res = run_exp5()
    print(f"[exp5] Saved {OUT_PATH} in {res['meta']['elapsed_sec']:.1f}s")
