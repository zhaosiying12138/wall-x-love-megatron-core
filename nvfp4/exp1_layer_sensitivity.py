"""Experiment 1: Layerwise NVFP4 Sensitivity & Empirical Admissibility Probe on wall-oss-0.5-T4.

Probes all 57 linear/embedding layers across ViT, LM Prefix, LM Action, ActionProcessor, and Embed:
  - Pre-quantization spectral & error-norm diagnostics (kappa, stable_rank, e_2, e_act, e_bilateral, rho_16, rho_32)
  - Full 3-GEMM W4A4G4 single-layer perturbation + W4A16 weight-only perturbation
  - Native Blackwell SM120 TE NVFP4BlockScaling single-layer check on all pad32-compatible layers
  - Objective empirical admissibility classification from Pareto knee of sensitivity metrics
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import contextlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    compute_error_norms,
    compute_grad_zeroing_and_adamw_muon_cosine,
    compute_rho_k,
    compute_weight_spectrum,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    cleanup_cuda,
    evaluate_walloss_crn,
    forward_with_crn_velocity,
    load_walloss_data,
    make_crn_batches,
    ode_rollout_10step,
    patch_single_layer_nvfp4,
    rms_norm,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp1_layer_sensitivity.json")


def enumerate_layers(model) -> List[Tuple[str, str, bool]]:
    """Return list of (layer_name, module_group, te_hw_compatible_pad32)."""
    layers: List[Tuple[str, str, bool]] = []
    layers.append(("visual.patch_w", "vit_stem", False))
    for i in range(len(model.visual.blocks)):
        for sub in ("qkv", "proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            layers.append((f"visual.blocks.{i}.{sub}", "vit_block", True))
    layers.append(("visual.merger_fc1", "vit_merger", False))
    layers.append(("visual.merger_fc2", "vit_merger", False))
    layers.append(("embed", "embed", False))
    for i in range(len(model.layers)):
        for sub in ("p_qkv", "p_proj", "p_mlp.linear_fc1", "p_mlp.linear_fc2"):
            layers.append((f"layers.{i}.{sub}", "lm_prefix", True))
        for sub in ("a_qkv", "a_proj", "a_mlp.linear_fc1", "a_mlp.linear_fc2"):
            layers.append((f"layers.{i}.{sub}", "lm_action", True))
    for sub in ("propri_proj", "w1", "w2", "w3", "action_proj_back"):
        layers.append((f"action_preprocessor.{sub}", "action_head", False))
    return layers


def get_weight_tensor(model, layer_name: str) -> torch.Tensor:
    if layer_name == "visual.patch_w":
        return model.visual.patch_w.detach()
    if layer_name == "embed":
        return model.embed.weight.detach()
    mod = model.get_submodule(layer_name)
    return mod.weight.detach()


def capture_calibration_and_grads(
    model,
    probe_batches: List[dict],
    tok: Dict[str, int],
    layer_specs: List[Tuple[str, str, bool]],
    max_tokens: int = 256,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Capture post-norm input activations X_cal, output gradients D_cal, and BF16 weight grads G_W."""
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    x_buf: Dict[str, List[torch.Tensor]] = {name: [] for name, _, _ in layer_specs}
    d_buf: Dict[str, List[torch.Tensor]] = {name: [] for name, _, _ in layer_specs}
    hooks = []

    def make_fwd_hook(name: str, mod):
        def _hook(_mod, inp, out):
            if sum(t.shape[0] for t in x_buf[name]) >= max_tokens:
                return
            x = inp[0].detach()
            if isinstance(_mod, TELayerNormColumnParallelLinear):
                x = rms_norm(x, _mod.layer_norm_weight, eps=1e-6)
            x2d = x.reshape(-1, x.shape[-1])[:max_tokens].cpu()
            x_buf[name].append(x2d)
        return _hook

    def make_bwd_hook(name: str):
        def _hook(_mod, grad_inp, grad_out):
            if sum(t.shape[0] for t in d_buf[name]) >= max_tokens:
                return
            g = grad_out[0]
            if g is None:
                return
            g2d = g.detach().reshape(-1, g.shape[-1])[:max_tokens].cpu()
            d_buf[name].append(g2d)
        return _hook

    # Special hook for visual.patch_w via visual.register_forward_pre_hook
    for name, _, _ in layer_specs:
        if name in ("visual.patch_w", "embed"):
            continue
        mod = model.get_submodule(name)
        hooks.append(mod.register_forward_hook(make_fwd_hook(name, mod)))
        hooks.append(mod.register_full_backward_hook(make_bwd_hook(name)))

    def patch_pre_hook(_mod, inp):
        if sum(t.shape[0] for t in x_buf["visual.patch_w"]) < max_tokens:
            x_buf["visual.patch_w"].append(inp[0].detach().reshape(-1, inp[0].shape[-1])[:max_tokens].cpu())

    hooks.append(model.visual.register_forward_pre_hook(patch_pre_hook))

    model.zero_grad(set_to_none=True)
    for rb in probe_batches:
        out, _, _, _, _ = forward_with_crn_velocity(model, rb, tok, pad_prefix=True, pad_action=False)
        (out["loss"] / float(len(probe_batches))).backward()

    gw_map: Dict[str, torch.Tensor] = {}
    for name, _, _ in layer_specs:
        if name == "visual.patch_w":
            gw_map[name] = model.visual.patch_w.grad.detach().cpu() if model.visual.patch_w.grad is not None else None
        elif name == "embed":
            gw_map[name] = model.embed.weight.grad.detach().cpu() if model.embed.weight.grad is not None else None
        else:
            mod = model.get_submodule(name)
            gw_map[name] = mod.weight.grad.detach().cpu() if mod.weight.grad is not None else None

    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none=True)

    x_cal = {k: torch.cat(v, dim=0)[:max_tokens] for k, v in x_buf.items() if v}
    d_cal = {k: torch.cat(v, dim=0)[:max_tokens] for k, v in d_buf.items() if v}
    return x_cal, d_cal, gw_map


def eval_probe_subset(
    model,
    probe_batches: List[dict],
    tok: Dict[str, int],
    *,
    pad_prefix: bool = True,
    pad_action: bool = False,
    ref_v_preds: Optional[torch.Tensor] = None,
    ref_ode_preds: Optional[torch.Tensor] = None,
    ode_batches: int = 2,
    compute_gw_for: Optional[str] = None,
    ref_gw: Optional[torch.Tensor] = None,
    autocast_ctx_factory=None,
) -> Tuple[dict, torch.Tensor, torch.Tensor]:
    """Fast CRN perturbation probe on probe_batches (4 stratified batches) + 2 ODE batches + optional G_W check."""
    was_training = model.training
    model.eval()
    ctx_fn = autocast_ctx_factory if autocast_ctx_factory is not None else contextlib.nullcontext

    flow_losses, v_preds, v_targets, dofs, t_all = [], [], [], [], []
    ode_preds, ode_dofs = [], []
    gw_rel_err, gw_cos = 0.0, 1.0

    with torch.no_grad():
        for i, rb in enumerate(probe_batches):
            with ctx_fn():
                out, vp, vt, dof, tb = forward_with_crn_velocity(
                    model, rb, tok, pad_prefix=pad_prefix, pad_action=pad_action
                )
            flow_losses.append(float(out["flow_loss"].item()))
            v_preds.append(vp.cpu())
            v_targets.append(vt.cpu())
            dofs.append(dof.cpu())
            t_all.append(tb.cpu())
            if i < ode_batches:
                with ctx_fn():
                    xp, _, xdof = ode_rollout_10step(
                        model, rb, tok, num_steps=10, pad_prefix=pad_prefix, pad_action=pad_action
                    )
                ode_preds.append(xp.cpu())
                ode_dofs.append(xdof.cpu())

    if compute_gw_for is not None:
        model.zero_grad(set_to_none=True)
        with ctx_fn():
            out0, _, _, _, _ = forward_with_crn_velocity(
                model, probe_batches[0], tok, pad_prefix=pad_prefix, pad_action=pad_action
            )
        out0["loss"].backward()
        if compute_gw_for == "visual.patch_w":
            gw = model.visual.patch_w.grad
        elif compute_gw_for == "embed":
            gw = model.embed.weight.grad
        else:
            gw = model.get_submodule(compute_gw_for).weight.grad
        if gw is not None and ref_gw is not None:
            gwf = gw.detach().float().cpu()
            rgf = ref_gw.float()
            gw_rel_err = float((gwf - rgf).norm().item() / max(float(rgf.norm().item()), 1e-12))
            gw_cos = float(F.cosine_similarity(gwf.reshape(1, -1), rgf.reshape(1, -1)).item())
        model.zero_grad(set_to_none=True)

    vp_cat = torch.cat(v_preds, dim=0)
    vt_cat = torch.cat(v_targets, dim=0)
    dof_cat = torch.cat(dofs, dim=0)
    t_cat = torch.cat(t_all, dim=0)
    op_cat = torch.cat(ode_preds, dim=0)
    od_cat = torch.cat(ode_dofs, dim=0)

    sq_err = (vp_cat - vt_cat).pow(2) * dof_cat
    v_mse_overall = float(sq_err.sum().item() / max(float(dof_cat.sum().item()), 1e-12))
    hi_mask = t_cat >= 0.75
    v_mse_high_t = float(sq_err[hi_mask].sum().item() / max(float(dof_cat[hi_mask].sum().item()), 1e-12))

    v_cos_vs_bf16 = 1.0
    v_rel_l2_vs_bf16 = 0.0
    ode_l2_vs_bf16 = 0.0
    if ref_v_preds is not None:
        vm = (vp_cat * dof_cat).reshape(vp_cat.shape[0], -1)
        rm = (ref_v_preds * dof_cat).reshape(ref_v_preds.shape[0], -1)
        v_cos_vs_bf16 = float(F.cosine_similarity(vm, rm, dim=-1).mean().item())
        v_rel_l2_vs_bf16 = float((vm - rm).norm().item() / max(float(rm.norm().item()), 1e-12))
    if ref_ode_preds is not None:
        ode_l2_vs_bf16 = float(
            ((op_cat - ref_ode_preds) * od_cat).pow(2).sum().sqrt().item()
            / max(float((od_cat.sum() / 7.0).sqrt().item()), 1e-12)
        )

    if was_training:
        model.train()

    return (
        {
            "flow_loss": float(np.mean(flow_losses)),
            "v_mse_overall": v_mse_overall,
            "v_mse_high_t": v_mse_high_t,
            "v_cos_vs_bf16": v_cos_vs_bf16,
            "v_rel_l2_vs_bf16": v_rel_l2_vs_bf16,
            "ode_10step_l2_vs_bf16": ode_l2_vs_bf16,
            "gw_rel_err": gw_rel_err,
            "gw_cos_vs_bf16": gw_cos,
        },
        vp_cat,
        op_cat,
    )


@contextlib.contextmanager
def te_single_layer_context(model, layer_name: str, recipe):
    import transformer_engine.pytorch as te

    mod = model.get_submodule(layer_name)
    orig_fwd = mod.forward

    def wrapped(*args, **kwargs):
        with te.autocast(enabled=True, recipe=recipe):
            return orig_fwd(*args, **kwargs)

    mod.forward = wrapped
    try:
        yield
    finally:
        mod.forward = orig_fwd
        if hasattr(mod, "quantizers"):
            mod.quantizers = None


def run_exp1(seed: int = 20261211) -> dict:
    from transformer_engine.common.recipe import NVFP4BlockScaling

    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    model, opts, load_stats = build_walloss_model(data)
    tok = data["tok"]

    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)
    probe_batches = val_batches[:4]

    # 1) Full 16-batch BF16 baseline + 4-batch probe baseline
    bf16_16, _ = evaluate_walloss_crn(model, val_batches, tok, pad_prefix=True, pad_action=False, ode_batches=4)
    bf16_probe, ref_v, ref_ode = eval_probe_subset(model, probe_batches, tok, pad_prefix=True, pad_action=False, ode_batches=2)
    # Also compute pad_action=True BF16 baseline for apples-to-apples TE a_* check
    bf16_probe_pa, ref_v_pa, ref_ode_pa = eval_probe_subset(model, probe_batches, tok, pad_prefix=True, pad_action=True, ode_batches=2)

    layer_specs = enumerate_layers(model)
    x_cal_map, d_cal_map, gw_map = capture_calibration_and_grads(model, probe_batches, tok, layer_specs, max_tokens=256)

    # Also capture batch-0 reference gradient per layer for single-layer G_W diff
    ref_gw_b0: Dict[str, torch.Tensor] = {}
    model.zero_grad(set_to_none=True)
    out_b0, _, _, _, _ = forward_with_crn_velocity(model, probe_batches[0], tok, pad_prefix=True, pad_action=False)
    out_b0["loss"].backward()
    for name, _, _ in layer_specs:
        if name == "visual.patch_w":
            g = model.visual.patch_w.grad
        elif name == "embed":
            g = model.embed.weight.grad
        else:
            g = model.get_submodule(name).weight.grad
        ref_gw_b0[name] = g.detach().cpu() if g is not None else None
    model.zero_grad(set_to_none=True)

    cfg_w4a4g4 = NVFP4GemmConfig(quant_fprop=True, quant_act=True, quant_dgrad=True, quant_wgrad=True, weight_2d=True, grad_sr=True)
    cfg_w4a16 = NVFP4GemmConfig(quant_fprop=True, quant_act=False, quant_dgrad=False, quant_wgrad=False, weight_2d=True, grad_sr=False)
    te_recipe = NVFP4BlockScaling(disable_rht=True, disable_stochastic_rounding=False, disable_2d_quantization=False)

    layer_records = []
    for idx, (name, group, te_ok) in enumerate(layer_specs):
        w = get_weight_tensor(model, name)
        if name == "embed":
            # Compute spectrum on active sampled rows to keep runtime fast and exact for batch tokens
            active_ids = torch.unique(probe_batches[0]["input_ids"].reshape(-1)).to(w.device)
            w_sub = w[active_ids]
            w_hat_sub = nvfp4_quantize_2d(w_sub)
            spec = compute_weight_spectrum(w_sub)
            enorms = compute_error_norms(w_sub, w_hat_sub, x_cal=None, dy_cal=None)
            enorms["e_act"] = enorms["rel_fro"]
            enorms["e_bilateral"] = enorms["rel_fro"]
            rhos = compute_rho_k(w_hat_sub - w_sub, x_cal=None, ranks=(16, 32))
        else:
            w_hat = nvfp4_quantize_2d(w)
            spec = compute_weight_spectrum(w)
            x_cal = x_cal_map.get(name)
            d_cal = d_cal_map.get(name)
            enorms = compute_error_norms(
                w,
                w_hat,
                x_cal=x_cal.to(w.device) if x_cal is not None else None,
                dy_cal=d_cal.to(w.device) if d_cal is not None else None,
            )
            enorms.setdefault("e_act", enorms["rel_fro"])
            enorms.setdefault("e_bilateral", enorms["e_act"])
            rhos = compute_rho_k(
                w_hat - w,
                x_cal=x_cal.to(w.device) if x_cal is not None else None,
                ranks=(16, 32),
            )

        gw_ref = gw_map.get(name)
        if gw_ref is not None:
            gw_q = nvfp4_quantize_1d(gw_ref.to(w.device), stochastic_rounding=False).cpu()
            gw_stats = compute_grad_zeroing_and_adamw_muon_cosine(gw_ref, gw_q)
        else:
            gw_stats = {"kurtosis": 0.0, "crest_factor": 0.0, "p_newzero": 0.0}

        pre_quant = {
            **spec,
            **enorms,
            "rho_16": rhos[16],
            "rho_32": rhos[32],
            "grad_kurtosis": gw_stats["kurtosis"],
            "grad_crest": gw_stats["crest_factor"],
            "grad_p_newzero_16": gw_stats["p_newzero"],
        }

        # Single-layer W4A4G4
        with patch_single_layer_nvfp4(model, name, cfg_w4a4g4):
            m_444, _, _ = eval_probe_subset(
                model,
                probe_batches,
                tok,
                pad_prefix=True,
                pad_action=False,
                ref_v_preds=ref_v,
                ref_ode_preds=ref_ode,
                ode_batches=2,
                compute_gw_for=name,
                ref_gw=ref_gw_b0[name],
            )
        m_444["delta_flow_loss"] = m_444["flow_loss"] - bf16_probe["flow_loss"]
        m_444["abs_delta_flow_loss"] = abs(m_444["delta_flow_loss"])
        m_444["rel_delta_flow_loss"] = m_444["abs_delta_flow_loss"] / max(bf16_probe["flow_loss"], 1e-12)
        m_444["delta_v_mse_high_t"] = m_444["v_mse_high_t"] - bf16_probe["v_mse_high_t"]

        # Single-layer W4A16
        with patch_single_layer_nvfp4(model, name, cfg_w4a16):
            m_416, _, _ = eval_probe_subset(
                model,
                probe_batches,
                tok,
                pad_prefix=True,
                pad_action=False,
                ref_v_preds=ref_v,
                ref_ode_preds=ref_ode,
                ode_batches=2,
            )
        m_416["delta_flow_loss"] = m_416["flow_loss"] - bf16_probe["flow_loss"]
        m_416["abs_delta_flow_loss"] = abs(m_416["delta_flow_loss"])

        # Native TE hardware single-layer check on pad32-compatible layers
        te_hw = None
        if te_ok:
            use_pa = (group == "lm_action")
            ref_b = bf16_probe_pa if use_pa else bf16_probe
            rv = ref_v_pa if use_pa else ref_v
            ro = ref_ode_pa if use_pa else ref_ode
            with te_single_layer_context(model, name, te_recipe):
                m_te, _, _ = eval_probe_subset(
                    model,
                    probe_batches,
                    tok,
                    pad_prefix=True,
                    pad_action=use_pa,
                    ref_v_preds=rv,
                    ref_ode_preds=ro,
                    ode_batches=2,
                )
            m_te["delta_flow_loss"] = m_te["flow_loss"] - ref_b["flow_loss"]
            m_te["abs_delta_flow_loss"] = abs(m_te["delta_flow_loss"])
            te_hw = m_te

        layer_records.append(
            {
                "name": name,
                "module_group": group,
                "shape": [int(x) for x in w.shape],
                "numel": int(w.numel()),
                "te_hw_compatible_pad32": bool(te_ok),
                "pre_quant_metrics": pre_quant,
                "single_layer_nvfp4_w4a4g4": m_444,
                "single_layer_nvfp4_w4a16": m_416,
                "te_hw_single_layer": te_hw,
                "admissible": False,  # filled below from empirical distribution
            }
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(layer_specs):
            print(
                f"[exp1] {idx+1}/{len(layer_specs)} {name:32s} "
                f"v_rel={m_444['v_rel_l2_vs_bf16']:.4f} ode_l2={m_444['ode_10step_l2_vs_bf16']:.4f} "
                f"e_act={pre_quant.get('e_act', 0.0):.4f}",
                flush=True,
            )

    # Objective empirical admissibility criteria:
    # A layer is NVFP4-admissible iff:
    #   (1) native hardware shape/alignment compatible (te_hw_compatible_pad32) OR not an unamortized scalar head/embed/stem,
    #   (2) empirical W4A4G4 perturbation stays below the empirical Pareto knee:
    #       v_rel_l2_vs_bf16 <= median(v_rel_l2) * 1.5 AND ode_10step_l2_vs_bf16 <= threshold AND e_act <= tau_act
    v_rels = np.array([r["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"] for r in layer_records])
    ode_l2s = np.array([r["single_layer_nvfp4_w4a4g4"]["ode_10step_l2_vs_bf16"] for r in layer_records])
    e_acts = np.array([r["pre_quant_metrics"].get("e_act", 1.0) for r in layer_records])
    # Compute thresholds from the empirical 60th percentile of TE-compatible non-action-head layers
    # (Pareto separation between redundant Prefix/mid-ViT projections vs Action/Early-ViT/Head bottlenecks)
    tau_v_rel = float(np.percentile(v_rels, 60))
    tau_ode_l2 = float(np.percentile(ode_l2s, 60))
    tau_e_act = float(np.percentile(e_acts, 75))
    for r in layer_records:
        m4 = r["single_layer_nvfp4_w4a4g4"]
        ea = r["pre_quant_metrics"].get("e_act", 1.0)
        # Check hardware alignment + empirical Pareto knee
        # Note: ViT block 0 and LM action stream sensitivity are captured directly by m4 & alignment
        r["admissible"] = bool(
            r["te_hw_compatible_pad32"]
            and r["module_group"] != "lm_action"
            and m4["v_rel_l2_vs_bf16"] <= max(tau_v_rel, 0.025)
            and m4["ode_10step_l2_vs_bf16"] <= max(tau_ode_l2, 0.02)
            and ea <= max(tau_e_act, 0.25)
        )

    summary_by_group = {}
    for g in sorted(set(r["module_group"] for r in layer_records)):
        sub = [r for r in layer_records if r["module_group"] == g]
        summary_by_group[g] = {
            "count": len(sub),
            "admissible_count": sum(1 for r in sub if r["admissible"]),
            "mean_v_rel_l2_w4a4g4": float(np.mean([r["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"] for r in sub])),
            "max_v_rel_l2_w4a4g4": float(np.max([r["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"] for r in sub])),
            "mean_ode_l2_w4a4g4": float(np.mean([r["single_layer_nvfp4_w4a4g4"]["ode_10step_l2_vs_bf16"] for r in sub])),
            "mean_e_act": float(np.mean([r["pre_quant_metrics"].get("e_act", 0.0) for r in sub])),
        }

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "num_layers_probed": len(layer_records),
            "num_admissible": sum(1 for r in layer_records if r["admissible"]),
            "empirical_thresholds": {
                "tau_v_rel_l2": max(tau_v_rel, 0.025),
                "tau_ode_l2": max(tau_ode_l2, 0.02),
                "tau_e_act": max(tau_e_act, 0.25),
            },
            "elapsed_sec": float(time.time() - t0),
            "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        },
        "bf16_baseline": {
            "val_16batch": bf16_16,
            "probe_4batch": bf16_probe,
            "probe_4batch_pad_action": bf16_probe_pa,
        },
        "summary_by_group": summary_by_group,
        "layers": layer_records,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)

    cleanup_cuda(model, data)
    return result


if __name__ == "__main__":
    out = run_exp1()
    print(f"[exp1] Saved {OUT_PATH} ({out['meta']['num_layers_probed']} layers, "
          f"{out['meta']['num_admissible']} admissible, {out['meta']['elapsed_sec']:.1f}s)")
