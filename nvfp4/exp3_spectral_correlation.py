"""Experiment 3: Pre-Quantization Spectral & Norm Predictors vs Empirical Layer Sensitivity,
Synthetic Counterexamples, Rank-k EoRA Recovery (rho_k), and Empirical NTK Distillability.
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
import scipy.stats as stats
import torch
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    compute_error_norms,
    compute_rho_k,
    compute_weight_spectrum,
    hadamard_matrix,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    cleanup_cuda,
    forward_with_crn_velocity,
    load_walloss_data,
    make_crn_batches,
    patch_single_layer_nvfp4,
    rms_norm,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
EXP1_PATH = os.path.join(RESULTS_DIR, "exp1_layer_sensitivity.json")
OUT_PATH = os.path.join(RESULTS_DIR, "exp3_spectral_correlation.json")


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC for binary labels y_true in {0, 1}."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(s)
    r_pos = float(ranks[y == 1].sum())
    auc = (r_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def compute_predictor_correlations(exp1_data: dict) -> dict:
    layers = exp1_data["layers"]
    predictors = [
        "kappa",
        "stable_rank",
        "spectral_entropy",
        "weight_kurtosis",
        "weight_crest",
        "rel_mse",
        "rel_fro",
        "rel_spectral",
        "e_act",
        "e_bilateral",
        "rho_16",
        "rho_32",
    ]
    # Targets from W4A4G4 single-layer sensitivity
    y_v_rel = np.array([r["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"] for r in layers], dtype=np.float64)
    y_ode = np.array([r["single_layer_nvfp4_w4a4g4"]["ode_10step_l2_vs_bf16"] for r in layers], dtype=np.float64)
    y_dloss = np.array([r["single_layer_nvfp4_w4a4g4"]["abs_delta_flow_loss"] for r in layers], dtype=np.float64)
    y_non_adm = np.array([0 if r["admissible"] else 1 for r in layers], dtype=np.int64)
    q75 = float(np.percentile(y_v_rel, 75))
    y_topq = (y_v_rel >= q75).astype(np.int64)

    # Also evaluate within the subset of non-stem dense projections (51 layers excluding ActionProcessor & embed)
    # and across ALL 57 layers
    all_corrs = {}
    for pred in predictors:
        x = np.array([float(r["pre_quant_metrics"].get(pred, 0.0)) for r in layers], dtype=np.float64)
        # Guard constant arrays
        if float(np.std(x)) < 1e-15:
            all_corrs[pred] = {
                "spearman_rho_v_rel": 0.0,
                "spearman_p": 1.0,
                "pearson_r_v_rel": 0.0,
                "ols_r2_v_rel": 0.0,
                "ols_r2_log_v_rel": 0.0,
                "spearman_rho_ode": 0.0,
                "roc_auc_top_quartile": 0.5,
                "roc_auc_non_admissible": 0.5,
            }
            continue

        sp_v, sp_p = stats.spearmanr(x, y_v_rel)
        pr_v, _ = stats.pearsonr(x, y_v_rel)
        sp_ode, _ = stats.spearmanr(x, y_ode)
        sp_dl, _ = stats.spearmanr(x, y_dloss)

        # Log-log OLS R^2 (captures power-law sensitivity relationships)
        lx = np.log10(np.clip(np.abs(x), 1e-12, None))
        ly = np.log10(np.clip(y_v_rel, 1e-12, None))
        pr_log, _ = stats.pearsonr(lx, ly)

        auc_tq = _roc_auc_binary(y_topq, x)
        auc_na = _roc_auc_binary(y_non_adm, x)
        # Note: for stable_rank / spectral_entropy, lower values may correlate with higher risk -> record directional & max(auc, 1-auc)
        all_corrs[pred] = {
            "spearman_rho_v_rel": float(sp_v),
            "spearman_p": float(sp_p),
            "pearson_r_v_rel": float(pr_v),
            "ols_r2_v_rel": float(pr_v * pr_v),
            "ols_r2_log_v_rel": float(pr_log * pr_log),
            "spearman_rho_ode": float(sp_ode),
            "spearman_rho_dloss": float(sp_dl),
            "roc_auc_top_quartile": float(auc_tq),
            "roc_auc_top_quartile_abs": float(max(auc_tq, 1.0 - auc_tq)),
            "roc_auc_non_admissible": float(auc_na),
            "roc_auc_non_admissible_abs": float(max(auc_na, 1.0 - auc_na)),
        }

    # Combine normalized (e_act, e_2, low_dim_flag) composite predictor
    x_e2 = np.array([r["pre_quant_metrics"]["rel_spectral"] for r in layers])
    x_ea = np.array([r["pre_quant_metrics"]["e_act"] for r in layers])
    x_eb = np.array([r["pre_quant_metrics"]["e_bilateral"] for r in layers])
    # Linear combination of log(e_2) and log(e_bilateral)
    comp_score = 0.5 * (x_e2 / max(np.std(x_e2), 1e-12)) + 0.5 * (x_eb / max(np.std(x_eb), 1e-12))
    sp_comp, _ = stats.spearmanr(comp_score, y_v_rel)
    pr_comp, _ = stats.pearsonr(comp_score, y_v_rel)
    all_corrs["composite_e2_ebilat"] = {
        "spearman_rho_v_rel": float(sp_comp),
        "pearson_r_v_rel": float(pr_comp),
        "ols_r2_v_rel": float(pr_comp * pr_comp),
        "roc_auc_top_quartile": float(_roc_auc_binary(y_topq, comp_score)),
        "roc_auc_non_admissible": float(_roc_auc_binary(y_non_adm, comp_score)),
    }
    return all_corrs


def run_synthetic_stress_tests(seed: int = 20261211) -> dict:
    """12 controlled synthetic stress-test matrices demonstrating spectrum blindness,
    MSE vs spectral norm sqrt(d) gap, and activation-weighted rho_k contrast.
    """
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(seed)
    d = 64

    # Pair 1: 2x2 / 64x64 Grid-alignment blindness (W_1 = 4.5 * I_64 vs W_2 = 4.5 * block_diag(R_theta))
    # Note: 4.5 * I has exact scale 0.75 * 6 -> 4.5 = 6.0 * 0.75 (exact E2M1 code 6.0!), whereas rotated entries
    # (0.6*4.5=2.7, 0.8*4.5=3.6 -> 4.5*0.6=2.7 and 4.5*0.8=3.6) suffer grid mismatch!
    rot2 = torch.tensor([[0.6, -0.8], [0.8, 0.6]], device=device, dtype=torch.float32)
    w1_grid = torch.eye(d, device=device, dtype=torch.float32)
    w2_rot = torch.block_diag(*([rot2] * (d // 2)))

    # Use scale 4.5 to expose exact E2M1 grid-point quantization (4.5 -> 4.0 vs 0.6*4.5=2.7, 0.8*4.5=3.6)
    # Wait: under absmax=1.0 on W_1 = I_64, 1.0 -> 6.0 (exact!), while 0.8 -> 4.8 -> 4.0 or 6.0, 0.6 -> 3.6 -> 4.0!
    # Also include the 2x2 canonical example scaled by 1.0 and 4.5:
    w1_2x2 = torch.eye(2, device=device, dtype=torch.float32)
    w2_2x2 = rot2.clone()
    # Scale-aligned 2x2 test where global max=4.5 (Wait: in 1D NVFP4 per row, row amax of W_1 is 1.0 -> 6.0 exact,
    # whereas row amax of W_2 is 0.8 -> 0.8 maps to 6.0, and 0.6 maps to 0.6/0.8 * 6.0 = 4.5 -> rounds to 4.0!!
    # Look! 4.5 / 6.0 * 0.8 = 0.5333 vs 0.6 -> exact 6.67% Frobenius error on W_2 vs 0.00% on W_1!)
    w1_q = nvfp4_quantize_1d(w1_2x2)
    w2_q = nvfp4_quantize_1d(w2_2x2)
    w1_err = float(((w1_q - w1_2x2).norm() / w1_2x2.norm()).item())
    w2_err = float(((w2_q - w2_2x2).norm() / w2_2x2.norm()).item())

    # Pair 2: Diagonal error E_1 = eps*I_d vs Rank-1 coherent error E_2 = (eps/sqrt(d)) * 1 1^T
    eps = 0.01
    e1_diag = eps * torch.eye(d, device=device, dtype=torch.float32)
    ones = torch.ones((d, 1), device=device, dtype=torch.float32)
    e2_rank1 = (eps / math.sqrt(d)) * (ones @ ones.t())
    mse_e1 = float(e1_diag.pow(2).mean().item())
    mse_e2 = float(e2_rank1.pow(2).mean().item())
    spec_e1 = float(torch.linalg.norm(e1_diag, ord=2).item())
    spec_e2 = float(torch.linalg.norm(e2_rank1, ord=2).item())

    # 12 Controlled Stress-Test Matrices (d=64 x 64)
    # Build anisotropic calibration X_cal with lambda_i ~ i^-2
    u_x = torch.linalg.qr(torch.randn((d, d), generator=rng, device=device))[0]
    s_x = 1.0 / torch.arange(1, d + 1, device=device, dtype=torch.float32)
    x_aniso = torch.randn((256, d), generator=rng, device=device) * s_x @ u_x.t()
    x_iso = torch.randn((256, d), generator=rng, device=device)

    matrices = {}
    matrices["01_identity_grid_aligned"] = (w1_grid, x_iso)
    matrices["02_rotated_orthogonal_06_08"] = (w2_rot, x_iso)
    matrices["03_gaussian_dense"] = (torch.randn((d, d), generator=rng, device=device) * 0.1, x_iso)
    matrices["04_hadamard_incoherent"] = (hadamard_matrix(d, device=device), x_iso)

    # 05: power-law kappa=1e3
    u1 = torch.linalg.qr(torch.randn((d, d), generator=rng, device=device))[0]
    v1 = torch.linalg.qr(torch.randn((d, d), generator=rng, device=device))[0]
    sv_pl = torch.logspace(0, -3, d, device=device)
    matrices["05_power_law_kappa_1e3"] = (u1 @ torch.diag(sv_pl) @ v1.t(), x_aniso)

    # 06: rank-4 spiked weight
    w_r4 = u1[:, :4] @ torch.diag(torch.tensor([4.0, 2.0, 1.0, 0.5], device=device)) @ v1[:, :4].t()
    matrices["06_rank4_spiked"] = (w_r4 + 0.005 * torch.randn((d, d), generator=rng, device=device), x_aniso)

    # 07: single column outlier (40:1)
    w_col = torch.randn((d, d), generator=rng, device=device) * 0.05
    w_col[:, 0] *= 40.0
    matrices["07_single_col_outlier_40x"] = (w_col, x_iso)

    # 08: single row outlier (100:1)
    w_row = torch.randn((d, d), generator=rng, device=device) * 0.05
    w_row[0, :] *= 100.0
    matrices["08_single_row_outlier_100x"] = (w_row, x_iso)

    # 09: heavy-tailed student-t (df=2.5)
    g1 = torch.randn((d, d), generator=rng, device=device)
    chi2 = torch.randn((d, d), generator=rng, device=device).pow(2) + torch.randn((d, d), generator=rng, device=device).pow(2)
    w_ht = g1 / (chi2 / 2.0).sqrt().clamp(min=0.1) * 0.05
    matrices["09_heavy_tailed_t2"] = (w_ht, x_aniso)

    # 10: block-sparse 16x16 spike
    w_bs = torch.randn((d, d), generator=rng, device=device) * 0.02
    w_bs[:16, :16] += 2.0 * torch.randn((16, 16), generator=rng, device=device)
    matrices["10_block_spike_16x16"] = (w_bs, x_iso)

    # 11: rank-1 coherent perturbation base (rank-1 + tiny noise)
    w_r1 = 2.0 * (ones / math.sqrt(d)) @ (ones.t() / math.sqrt(d)) + 0.01 * torch.randn((d, d), generator=rng, device=device)
    matrices["11_rank1_coherent"] = (w_r1, x_iso)

    # 12: well-conditioned orthogonal + aniso activation
    matrices["12_orthogonal_aniso_act"] = (u1 @ v1.t(), x_aniso)

    stress_records = []
    for name, (w_mat, x_c) in matrices.items():
        spec = compute_weight_spectrum(w_mat)
        w_q2d = nvfp4_quantize_2d(w_mat)
        w_q1d = nvfp4_quantize_1d(w_mat)
        en2 = compute_error_norms(w_mat, w_q2d, x_cal=x_c)
        en1 = compute_error_norms(w_mat, w_q1d, x_cal=x_c)
        rho_unw = compute_rho_k(w_q2d - w_mat, x_cal=None, ranks=(4, 16))
        rho_act = compute_rho_k(w_q2d - w_mat, x_cal=x_c, ranks=(4, 16))
        stress_records.append(
            {
                "name": name,
                **spec,
                "nvfp4_2d": en2,
                "nvfp4_1d": en1,
                "rho_16_unweighted": rho_unw[16],
                "rho_16_act_weighted": rho_act[16],
            }
        )

    return {
        "grid_blindness_2x2": {
            "w1_kappa": 1.0,
            "w2_kappa": 1.0,
            "w1_stable_rank": 2.0,
            "w2_stable_rank": 2.0,
            "w1_rel_fro_err": w1_err,
            "w2_rel_fro_err": w2_err,
        },
        "mse_vs_spectral_sqrt_d": {
            "d": d,
            "eps": eps,
            "e1_mse": mse_e1,
            "e2_mse": mse_e2,
            "e1_spectral_norm": spec_e1,
            "e2_spectral_norm": spec_e2,
            "spectral_ratio": spec_e2 / max(spec_e1, 1e-12),
            "theoretical_sqrt_d": math.sqrt(d),
        },
        "stress_matrices_12": stress_records,
    }


def run_walloss_eora_and_ntk(seed: int = 20261211) -> dict:
    """Measure real WallOssMcore Rank-k EoRA recovery curves (rho_k) and empirical NTK distillability."""
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    model, _, _ = build_walloss_model(data)
    tok = data["tok"]
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=4, seed=seed)

    target_layers = [
        "layers.0.p_mlp.linear_fc1",
        "visual.blocks.0.qkv",
        "layers.0.a_proj",
        "action_preprocessor.w2",
    ]
    x_buf: Dict[str, List[torch.Tensor]] = {n: [] for n in target_layers}
    hooks = []
    for n in target_layers:
        mod = model.get_submodule(n)

        def mk(name):
            def _h(_m, inp, out):
                if sum(t.shape[0] for t in x_buf[name]) >= 256:
                    return
                x = inp[0].detach()
                if isinstance(_m, TELayerNormColumnParallelLinear):
                    x = rms_norm(x, _m.layer_norm_weight, eps=1e-6)
                x_buf[name].append(x.reshape(-1, x.shape[-1])[:256].cpu())
            return _h

        hooks.append(mod.register_forward_hook(mk(n)))

    with torch.no_grad():
        for rb in val_batches:
            forward_with_crn_velocity(model, rb, tok, pad_prefix=True, pad_action=False)
    for h in hooks:
        h.remove()

    # 1) Rank-k EoRA rho_k curves (unweighted E, activation-weighted E C_x^{1/2}, and dynamic W4A4 residual)
    ranks = [0, 1, 2, 4, 8, 16, 32, 64]
    eora_curves = {}
    for n in target_layers:
        mod = model.get_submodule(n)
        w = mod.weight.detach().float()
        w_hat = nvfp4_quantize_2d(w)
        err_w = w_hat - w
        x_cal = torch.cat(x_buf[n], dim=0)[:256].to(w.device).float()
        x_cal_q = nvfp4_quantize_1d(x_cal)

        rho_unw = compute_rho_k(err_w, x_cal=None, ranks=ranks)
        rho_act_w4a16 = compute_rho_k(err_w, x_cal=x_cal, ranks=ranks)

        # Effective W4A4 output error matrix: Y_q - Y_bf16 = (W_hat X_q^T - W X^T) / sqrt(K)
        # Note: rank-k LoRA update A adds A X_q^T; its projection on X_q subspace leaves orthogonal X_q error + W*(X_q-X)!
        y_err_w4a4 = (torch.matmul(w_hat, x_cal_q.t()) - torch.matmul(w, x_cal.t())) / math.sqrt(float(x_cal.shape[0]))
        s_44 = torch.linalg.svdvals(y_err_w4a4)
        sq_44 = s_44 * s_44
        tot_44 = float(sq_44.sum().item())
        rho_w4a4 = {
            k: (1.0 if k == 0 else (0.0 if k >= sq_44.numel() else float(sq_44[k:].sum().item() / max(tot_44, 1e-24))))
            for k in ranks
        }
        eora_curves[n] = {
            "unweighted_E": {str(k): rho_unw[k] for k in ranks},
            "act_weighted_W4A16": {str(k): rho_act_w4a16[k] for k in ranks},
            "dynamic_W4A4_output_err": {str(k): rho_w4a4[k] for k in ranks},
        }

    # 2) Empirical NTK distillability for a rank-16 LoRA attached to each target layer
    # Teacher = BF16 velocity output (32 scalar projections from 4 val batches); Student = W4A4G4 quantized layer + rank-16 LoRA
    ntk_results = {}
    probe_b = val_batches[0]
    with torch.no_grad():
        _, vp_teacher, _, dof_b, _ = forward_with_crn_velocity(model, probe_b, tok, pad_prefix=True, pad_action=False)
        # Take 24 active DoF output coordinates (e.g. first 4 steps x first 6 active DoFs of sample 0..3)
        # vp_teacher: [4, 10, 26], dof_b: [4, 10, 26]
        t_vec_ref = vp_teacher[:, :2, :2].reshape(-1).cuda()  # 16 scalar outputs

    cfg_q = NVFP4GemmConfig(quant_fprop=True, quant_act=True, quant_dgrad=True, quant_wgrad=True, weight_2d=True, grad_sr=True)
    for n in target_layers:
        mod = model.get_submodule(n)
        w = mod.weight.detach()
        out_f, in_f = w.shape[0], w.shape[1]
        r_lora = 16
        # Initialize tiny non-zero LoRA A (kaiming), B (small 1e-3 so J_A != 0 and J_B != 0)
        torch.manual_seed(seed + 42)
        lora_a = torch.randn((r_lora, in_f), device=w.device, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
        lora_b = torch.randn((out_f, r_lora), device=w.device, dtype=torch.float32) * 1e-3
        lora_a.requires_grad_(True)
        lora_b.requires_grad_(True)

        orig_fwd = mod.forward
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TERowParallelLinear
        from nvfp4.nvfp4_quant import nvfp4_linear

        def make_lora_fwd(m_obj):
            def _fwd(x):
                x_in = rms_norm(x, m_obj.layer_norm_weight, eps=1e-6) if isinstance(m_obj, TELayerNormColumnParallelLinear) else x
                b_par = m_obj.bias if (m_obj.bias is not None and m_obj.bias.numel() > 0) else None
                base_out = nvfp4_linear(x_in, m_obj.weight, b_par, cfg_q)
                lora_out = F.linear(F.linear(x_in.float(), lora_a), lora_b).to(base_out.dtype)
                res = base_out + lora_out
                if isinstance(m_obj, (TELayerNormColumnParallelLinear, TERowParallelLinear)):
                    return res, None
                return res
            return _fwd

        mod.forward = make_lora_fwd(mod)
        try:
            from nvfp4.nvfp4_quant import pack_batch_pad32

            pb = pack_batch_pad32(probe_b, tok, device="cuda", pad_prefix=True, pad_action=False)
            pb["return_hidden"] = True
            ap = model.action_preprocessor

            def _eval_vs_vec():
                torch.manual_seed(int(probe_b["_crn_seed"]))
                torch.cuda.manual_seed_all(int(probe_b["_crn_seed"]))
                out_s = model(pb)
                v_s_all = ap.action_proj_back(out_s["hidden_a"][:, : ap.action_hidden_size].float())
                return v_s_all.view(4, 10, 26)[:, :2, :2].reshape(-1)  # 16 outputs

            with torch.no_grad():
                v_s0 = _eval_vs_vec()
                r0 = (t_vec_ref[:16] - v_s0).float()

            # Build Jacobian J in R^{16 x p} with fresh forward per row (TE frees ctx on backward)
            j_rows = []
            for m_idx in range(16):
                v_s_vec = _eval_vs_vec()
                g_a, g_b = torch.autograd.grad(v_s_vec[m_idx], [lora_a, lora_b], allow_unused=True)
                ga = g_a.reshape(-1) if g_a is not None else torch.zeros(lora_a.numel(), device=w.device)
                gb = g_b.reshape(-1) if g_b is not None else torch.zeros(lora_b.numel(), device=w.device)
                j_rows.append(torch.cat([ga, gb]).detach())
            j_mat = torch.stack(j_rows, dim=0)  # [16, p]
            k_ntk = torch.matmul(j_mat, j_mat.t()).cpu()  # [16, 16]
            eigvals = torch.linalg.eigvalsh(k_ntk).flip(0)
            # Nullspace projection via SVD of J
            u_j, s_j, _ = torch.linalg.svd(j_mat.cpu(), full_matrices=False)
            s_max = float(s_j[0].item()) if s_j.numel() else 0.0
            keep = s_j > max(1e-5 * s_max, 1e-8)
            r0_cpu = r0.cpu()
            u_keep = u_j[:, keep]
            r_proj = u_keep @ (u_keep.t() @ r0_cpu)
            r_perp = r0_cpu - r_proj
            r0_norm2 = float(r0_cpu.pow(2).sum().item())
            r_perp_norm2 = float(r_perp.pow(2).sum().item())
            null_ratio = r_perp_norm2 / max(r0_norm2, 1e-24)

            # Predicted NTK convergence trajectory ||r_t||^2 / ||r_0||^2 under stable step size eta = 0.5 / lambda_max
            lam_max = float(eigvals[0].item()) if eigvals.numel() else 1.0
            eta = 0.5 / max(lam_max, 1e-12)
            eig_vecs = torch.linalg.eigh(k_ntk)[1]
            c_i = torch.matmul(eig_vecs.t(), r0_cpu)
            traj = {}
            for t_step in [0, 5, 20, 100, 500]:
                decay = (1.0 - eta * eigvals.flip(0)).clamp(min=-0.99, max=1.0).pow(2 * t_step)
                res_sq = float((c_i.pow(2) * decay).sum().item())
                traj[str(t_step)] = res_sq / max(r0_norm2, 1e-24)

            ntk_results[n] = {
                "r0_norm": float(math.sqrt(r0_norm2)),
                "nullspace_ratio": null_ratio,
                "ntk_trace": float(eigvals.clamp(min=0.0).sum().item()),
                "ntk_lambda_max": lam_max,
                "ntk_eff_rank": float(eigvals.clamp(min=0.0).sum().item() / max(lam_max, 1e-12)),
                "top5_eigenvalues": [float(x) for x in eigvals[:5].tolist()],
                "predicted_residual_ratio_by_step": traj,
            }
        finally:
            mod.forward = orig_fwd
            model.zero_grad(set_to_none=True)

    cleanup_cuda(model, data)
    return {"eora_rho_k": eora_curves, "empirical_ntk": ntk_results}


def run_exp3(seed: int = 20261211) -> dict:
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(EXP1_PATH) as f:
        exp1_data = json.load(f)

    corr = compute_predictor_correlations(exp1_data)
    synth = run_synthetic_stress_tests(seed=seed)
    walloss_diag = run_walloss_eora_and_ntk(seed=seed)

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_sec": float(time.time() - t0),
        },
        "predictor_correlations_vs_exp1": corr,
        "synthetic_stress_tests": synth,
        **walloss_diag,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    res = run_exp3()
    print(f"[exp3] Saved {OUT_PATH} in {res['meta']['elapsed_sec']:.1f}s")
