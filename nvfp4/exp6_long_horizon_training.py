"""Experiment 6: Long-Horizon (1,200-step) NVFP4 VLA Training Validation,
Multi-Dimensional Telemetry (R3), and First-Principles Diagnostic Refinement (R2).

Part A: WallOssMcore (783.9M params) on LIBERO-10, 1,200 optimizer steps
  - bf16_baseline
  - te_nvfp4_all_mot_naive_pad32 (48 TE layers, 1D + RTN, pad_action=True)
  - te_nvfp4_naive_prefix_vit     (32 Exp1-admissible layers, 1D + RTN)
  - te_nvfp4_sr2d_prefix_vit      (32 Exp1-admissible layers, 2D + SR — Round 1 methodology)
  - Conditional R2 refined recipe(s) if Trigger Gates T1 or T2 fire

Part B: Controlled Dual-Head (CE + Flow-Matching) Proxy, 1,200 optimizer steps
  - bf16
  - naive
  - sr2d
  - mixed_rht
  - Conditional R2 refined recipe(s) if Trigger Gates T1 or T2 fire
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvfp4.exp2_loss_gap_recipes import (
    DualHeadProxyModel,
    _ToggleAutocastCtx,
    _sample_dual_batch,
)
from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    NVFP4SimulatedLinear,
    apply_block_hadamard,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    cleanup_cuda,
    evaluate_walloss_crn,
    load_walloss_data,
    make_crn_batches,
    rms_norm,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
DEFAULT_OUT_PATH = os.path.join(RESULTS_DIR, "exp6_long_horizon_training.json")

PART_A_MONITORED_LAYERS = [
    "visual.blocks.0.qkv",
    "visual.blocks.3.mlp.linear_fc2",
    "layers.0.p_qkv",
    "layers.0.p_mlp.linear_fc1",
    "layers.2.p_mlp.linear_fc2",
    "layers.0.a_mlp.linear_fc2",
    "action_preprocessor.w2",
]

PART_B_MONITORED_LAYERS = [
    "blocks.0.qkv",
    "blocks.0.fc1",
    "blocks.3.fc2",
]


# ---------------------------------------------------------------------------
# Generic Statistical, Quantization & RNG Hygiene Helpers
# ---------------------------------------------------------------------------
def _save_rng_state() -> dict:
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "np": np.random.get_state(),
    }


def _restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["np"])


def _tensor_tail_stats(x: torch.Tensor) -> Dict[str, float]:
    xf = x.detach().float()
    if xf.numel() == 0:
        return {"kurtosis": 0.0, "crest": 0.0, "outlier_frac_3std": 0.0}
    rms = float(xf.pow(2).mean().sqrt().item())
    crest = float(xf.abs().max().item()) / max(rms, 1e-24)
    xd = xf.double()
    centered = xd - xd.mean()
    std = float(centered.std(unbiased=False).item())
    if std <= 1e-24:
        kurtosis = 0.0
        outlier_frac = 0.0
    else:
        kurtosis = float(((centered / std).pow(4).mean()).item())
        outlier_frac = float((centered.abs() > 3.0 * std).float().mean().item())
    return {
        "kurtosis": float(kurtosis),
        "crest": float(crest),
        "outlier_frac_3std": float(outlier_frac),
    }


def _quant_sqnr_and_rel_err(x: torch.Tensor, qx: torch.Tensor) -> Tuple[float, float]:
    xf = x.detach().float()
    qxf = qx.detach().float()
    sig_sq = float(xf.pow(2).sum().item())
    diff = qxf - xf
    err_sq = float(diff.pow(2).sum().item())
    sqnr_db = 0.0 if sig_sq <= 1e-24 else float(10.0 * math.log10(sig_sq / max(err_sq, 1e-24)))
    rel_fro = float(math.sqrt(err_sq) / max(math.sqrt(sig_sq), 1e-12))
    return sqnr_db, rel_fro


def _grad_zeroing_rate(g: torch.Tensor, g_q: torch.Tensor) -> float:
    gf = g.detach().float()
    gqf = g_q.detach().float()
    nz = gf != 0.0
    n_nz = int(nz.sum().item())
    if n_nz == 0:
        return 0.0
    n_newzero = int((nz & (gqf == 0.0)).sum().item())
    return float(n_newzero / float(n_nz))


def _probe_tensor_triplet(
    *,
    weight: torch.Tensor,
    act: Optional[torch.Tensor],
    grad: Optional[torch.Tensor],
    weight_2d: bool,
    grad_sr: bool,
) -> Dict[str, float]:
    w_gpu = weight.detach().cuda() if not weight.is_cuda else weight.detach()
    w_tail = _tensor_tail_stats(w_gpu)
    w_q = (
        nvfp4_quantize_2d(w_gpu)
        if (weight_2d and w_gpu.ndim == 2)
        else nvfp4_quantize_1d(w_gpu, block_size=16, stochastic_rounding=False)
    )
    w_sqnr, w_rel = _quant_sqnr_and_rel_err(w_gpu, w_q)

    if act is not None and act.numel() > 0:
        a_gpu = act.detach().cuda() if not act.is_cuda else act.detach()
        a_tail = _tensor_tail_stats(a_gpu)
        a_q = nvfp4_quantize_1d(a_gpu, block_size=16, stochastic_rounding=False)
        a_sqnr, _ = _quant_sqnr_and_rel_err(a_gpu, a_q)
    else:
        a_tail = {"kurtosis": 0.0, "crest": 0.0, "outlier_frac_3std": 0.0}
        a_sqnr = 0.0

    if grad is not None and grad.numel() > 0:
        g_gpu = grad.detach().cuda() if not grad.is_cuda else grad.detach()
        g_tail = _tensor_tail_stats(g_gpu)
        g_q_rtn = nvfp4_quantize_1d(g_gpu, block_size=16, stochastic_rounding=False)
        p_nz_rtn = _grad_zeroing_rate(g_gpu, g_q_rtn)
        g_q_sr = nvfp4_quantize_1d(g_gpu, block_size=16, stochastic_rounding=True)
        p_nz_sr = _grad_zeroing_rate(g_gpu, g_q_sr)
        g_q_eff = g_q_sr if grad_sr else g_q_rtn
        g_sqnr, _ = _quant_sqnr_and_rel_err(g_gpu, g_q_eff)
    else:
        g_tail = {"kurtosis": 0.0, "crest": 0.0}
        p_nz_rtn = 0.0
        p_nz_sr = 0.0
        g_sqnr = 0.0

    return {
        "weight_kurtosis": w_tail["kurtosis"],
        "weight_crest": w_tail["crest"],
        "weight_outlier_frac_3std": w_tail["outlier_frac_3std"],
        "weight_sqnr_db": w_sqnr,
        "weight_rel_fro_err": w_rel,
        "act_kurtosis": a_tail["kurtosis"],
        "act_crest": a_tail["crest"],
        "act_outlier_frac_3std": a_tail["outlier_frac_3std"],
        "act_sqnr_db": a_sqnr,
        "grad_kurtosis": g_tail["kurtosis"],
        "grad_crest": g_tail["crest"],
        "p_newzero_g16": p_nz_rtn,
        "p_newzero_sr_g16": p_nz_sr,
        "grad_sqnr_db": g_sqnr,
    }


def _summarize_probe_layers(layer_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    vals = list(layer_metrics.values())
    if not vals:
        return {}
    return {
        "mean_weight_sqnr_db": float(np.mean([v["weight_sqnr_db"] for v in vals])),
        "mean_act_sqnr_db": float(np.mean([v["act_sqnr_db"] for v in vals])),
        "mean_grad_sqnr_db": float(np.mean([v["grad_sqnr_db"] for v in vals])),
        "mean_p_newzero_g16": float(np.mean([v["p_newzero_g16"] for v in vals])),
        "max_p_newzero_g16": float(np.max([v["p_newzero_g16"] for v in vals])),
        "mean_act_kurtosis": float(np.mean([v["act_kurtosis"] for v in vals])),
        "max_act_kurtosis": float(np.max([v["act_kurtosis"] for v in vals])),
        "mean_grad_kurtosis": float(np.mean([v["grad_kurtosis"] for v in vals])),
        "max_grad_kurtosis": float(np.max([v["grad_kurtosis"] for v in vals])),
        "mean_weight_outlier_frac_3std": float(np.mean([v["weight_outlier_frac_3std"] for v in vals])),
        "mean_act_outlier_frac_3std": float(np.mean([v["act_outlier_frac_3std"] for v in vals])),
    }


class _PinnedParamShadow:
    """Flat pinned-CPU FP32 shadow of optimizer main_params + 64 MiB GPU staging buffer
    for fast, ULP-exact ||theta_t - theta_{t-1}||_2 with zero extra GPU peak VRAM.
    """

    def __init__(self, params: List[torch.Tensor], chunk_elems: int = 16_000_000):
        self.params = params
        self.chunk_elems = int(chunk_elems)
        self.total_elems = int(sum(p.numel() for p in params))
        try:
            self.cpu_flat = torch.empty(
                self.total_elems, device="cpu", dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            self.cpu_flat = torch.empty(
                self.total_elems, device="cpu", dtype=torch.float32, pin_memory=False
            )
        self.views: List[torch.Tensor] = []
        off = 0
        with torch.no_grad():
            for p in params:
                n = p.numel()
                v = self.cpu_flat[off : off + n].view(p.shape)
                v.copy_(p.detach().float())
                self.views.append(v)
                off += n
        dev = params[0].device if params else torch.device("cuda")
        self.g_buf = torch.empty(min(self.chunk_elems, max(1, self.total_elems)), device=dev, dtype=torch.float32)
        self.diff_acc = torch.zeros((), device=dev, dtype=torch.float64)
        self.prev_acc = torch.zeros((), device=dev, dtype=torch.float64)

    def step_norm_and_update(self) -> Tuple[float, float]:
        self.diff_acc.zero_()
        self.prev_acc.zero_()
        with torch.no_grad():
            for p, sh in zip(self.params, self.views):
                pf = p.detach().float().reshape(-1)
                sh_f = sh.reshape(-1)
                n = pf.numel()
                for o in range(0, n, self.chunk_elems):
                    e = min(n, o + self.chunk_elems)
                    m = e - o
                    g_slice = self.g_buf[:m]
                    g_slice.copy_(sh_f[o:e], non_blocking=False)
                    d = pf[o:e] - g_slice
                    self.diff_acc.add_((d * d).sum(dtype=torch.float64))
                    self.prev_acc.add_((g_slice * g_slice).sum(dtype=torch.float64))
                    sh_f[o:e].copy_(pf[o:e], non_blocking=False)
        torch.cuda.synchronize()
        diff_sq = float(self.diff_acc.item())
        prev_sq = float(self.prev_acc.item())
        upd_norm = math.sqrt(max(diff_sq, 0.0))
        w_norm = math.sqrt(max(prev_sq, 1e-24))
        return float(upd_norm), float(upd_norm / max(w_norm, 1e-12))

    def close(self) -> None:
        self.views.clear()
        self.params = []
        del self.cpu_flat, self.g_buf, self.diff_acc, self.prev_acc


def _compute_stability_summary(per_step: List[dict], num_steps: int) -> Dict[str, Any]:
    losses = np.array([float(r["train_total_loss"]) for r in per_step], dtype=np.float64)
    gnorms = np.array([float(r["grad_norm"]) for r in per_step], dtype=np.float64)
    clipped = np.array([bool(r["was_clipped"]) for r in per_step], dtype=bool)
    all_finite = bool(all(bool(r["finite_ok"]) for r in per_step))

    # Rolling 50-step median spike ratio for step >= 300
    max_spike_ratio = 1.0
    spike_count_2x = 0
    if len(losses) >= 300:
        for idx in range(299, len(losses)):
            win = losses[max(0, idx - 50) : idx]
            med = float(np.median(win)) if win.size > 0 else float(losses[idx])
            ratio = float(losses[idx] / max(med, 1e-12))
            if ratio > max_spike_ratio:
                max_spike_ratio = ratio
            if ratio > 2.0:
                spike_count_2x += 1

    late_start = min(len(losses), int(0.666 * num_steps))
    late_losses = losses[late_start:] if late_start < len(losses) else losses
    late_clipped = clipped[late_start:] if late_start < len(clipped) else clipped

    late_slope = 0.0
    if len(late_losses) >= 4:
        xs = np.arange(len(late_losses), dtype=np.float64)
        late_slope = float(np.polyfit(xs, late_losses, 1)[0])

    return {
        "all_finite": all_finite,
        "clip_fraction": float(np.mean(clipped)) if clipped.size else 0.0,
        "late_clip_fraction": float(np.mean(late_clipped)) if late_clipped.size else 0.0,
        "max_grad_norm": float(np.max(gnorms)) if gnorms.size and all_finite else float("nan"),
        "mean_grad_norm": float(np.mean(gnorms)) if gnorms.size and all_finite else float("nan"),
        "late_max_spike_ratio_vs_roll50med": float(max_spike_ratio),
        "late_spike_count_gt_2x": int(spike_count_2x),
        "late_loss_mean": float(np.mean(late_losses)) if late_losses.size else 0.0,
        "late_loss_std": float(np.std(late_losses)) if late_losses.size else 0.0,
        "late_loss_slope_per_step": late_slope,
    }


def _batch_checksum(raw_b: dict) -> Tuple[int, float]:
    ids_sum = int(raw_b["input_ids"].sum().item())
    act_sum = float(raw_b["action_chunk"].double().sum().item())
    return ids_sum, act_sum


# ---------------------------------------------------------------------------
# Part A: WallOssMcore (LIBERO-10) Long-Horizon Helpers
# ---------------------------------------------------------------------------
def _configure_part_a_recipe(model, recipe_name: str) -> Tuple[dict, bool, dict]:
    """Configure TE NVFP4BlockScaling on WallOssMcore.

    Returns (controller_dict, pad_action, recipe_meta).
    """
    from transformer_engine.common.recipe import NVFP4BlockScaling

    if recipe_name == "bf16_baseline":
        return {"handles": [], "state": {"enabled": False}, "recipe_name": recipe_name}, False, {
            "quantized_layers_count": 0,
            "weight_2d": True,
            "grad_sr": True,
            "scope": "none (BF16/FP32)",
            "anneal_from_ratio": None,
        }

    is_naive = recipe_name in ("te_nvfp4_all_mot_naive_pad32", "te_nvfp4_naive_prefix_vit")
    rec = NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=is_naive,
        disable_2d_quantization=is_naive,
    )
    handles: List[_ToggleAutocastCtx] = []
    state = {"enabled": True}

    if recipe_name == "te_nvfp4_all_mot_naive_pad32":
        import transformer_engine.pytorch as te

        for lyr in model.layers:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            lyr.fp8_p = ctx
            handles.append(ctx)
            for sub_name in ("a_qkv", "a_proj", "a_mlp"):
                sub = getattr(lyr, sub_name)
                orig = sub.forward

                def make_w(fn):
                    def _w(*a, **kw):
                        if state["enabled"]:
                            with te.autocast(enabled=True, recipe=rec):
                                return fn(*a, **kw)
                        return fn(*a, **kw)
                    return _w

                sub.forward = make_w(orig)

        for blk in model.visual.blocks:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            blk.fp8 = ctx
            handles.append(ctx)

        return {"handles": handles, "state": state, "recipe_name": recipe_name}, True, {
            "quantized_layers_count": 48,
            "weight_2d": False,
            "grad_sr": False,
            "scope": "all_mot_48 (lm_prefix + lm_action + vit_block)",
            "anneal_from_ratio": None,
        }

    if recipe_name in (
        "te_nvfp4_naive_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit_annealed",
    ):
        for lyr in model.layers:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            lyr.fp8_p = ctx
            handles.append(ctx)
        for blk in model.visual.blocks:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            blk.fp8 = ctx
            handles.append(ctx)

        anneal_ratio = 0.8 if recipe_name == "te_nvfp4_sr2d_prefix_vit_annealed" else None
        return {"handles": handles, "state": state, "recipe_name": recipe_name}, False, {
            "quantized_layers_count": 32,
            "weight_2d": not is_naive,
            "grad_sr": not is_naive,
            "scope": "prefix_vit_32 (lm_prefix + vit_block)",
            "anneal_from_ratio": anneal_ratio,
        }

    if recipe_name == "te_nvfp4_mixed_scope_annealed":
        import transformer_engine.pytorch as te

        # Protect visual.blocks[0] (early ViT) and layers[0].p_qkv (early LM prefix QKV) + final 20% BF16 cool-down
        for b_idx in range(1, len(model.visual.blocks)):
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            model.visual.blocks[b_idx].fp8 = ctx
            handles.append(ctx)
        for l_idx in range(1, len(model.layers)):
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            model.layers[l_idx].fp8_p = ctx
            handles.append(ctx)
        for sub_name in ("p_proj", "p_mlp"):
            sub = getattr(model.layers[0], sub_name)
            orig = sub.forward

            def make_w(fn):
                def _w(*a, **kw):
                    if state["enabled"]:
                        with te.autocast(enabled=True, recipe=rec):
                            return fn(*a, **kw)
                    return fn(*a, **kw)
                return _w

            sub.forward = make_w(orig)

        return {"handles": handles, "state": state, "recipe_name": recipe_name}, False, {
            "quantized_layers_count": 27,
            "weight_2d": True,
            "grad_sr": True,
            "scope": "mixed_scope_27 (protect visual.blocks[0], layers[0].p_qkv, action, embed, merger, stem)",
            "anneal_from_ratio": 0.8,
        }

    raise ValueError(f"Unknown Part A recipe: {recipe_name}")


def _eval_prefix_lm_probe(
    model,
    val_batches: List[dict],
    tok: Dict[str, int],
    *,
    pad_prefix: bool,
    pad_action: bool,
    bf16_ref_logits: Optional[torch.Tensor] = None,
    kl_batches: int = 4,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    """Evaluate unsupervised Prefix LM next-token CE (all val_batches) and KL vs BF16 (val_batches[:kl_batches]).

    Strictly slices hidden_p[:T_p_real], excludes pad_p and special tokens, and aligns same-sample (b, t)->(b, t+1).
    """
    special_ids = [
        int(tok[k])
        for k in ("image", "propri", "vision_start", "vision_end", "action", "video")
        if k in tok and tok[k] is not None
    ]
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_ce_tokens = 0
    kl_logits_list: List[torch.Tensor] = []

    with torch.no_grad():
        for i, rb in enumerate(val_batches):
            pb = pack_batch_pad32(rb, tok, device="cuda", pad_prefix=pad_prefix, pad_action=pad_action)
            pb["return_hidden"] = True
            out = model(pb)

            ids = pb["input_ids"]
            dev = ids.device
            am = pb["attention_mask"].to(dev).bool()
            act = pb["moe_token_types"].to(dev).bool() & am
            pre = am & ~act
            t_p_real = int(pre.sum().item())

            if t_p_real == 0:
                del out, pb
                continue

            is_spec = torch.zeros_like(ids, dtype=torch.bool)
            for sid in special_ids:
                is_spec |= ids == sid

            valid_2d = torch.zeros_like(pre)
            valid_2d[:, :-1] = pre[:, :-1] & pre[:, 1:] & (~is_spec[:, :-1]) & (~is_spec[:, 1:])

            pre_flat = pre.reshape(-1)
            idx_p_real = pre_flat.nonzero().squeeze(1)
            valid_in_pre = valid_2d.reshape(-1)[pre_flat]

            if int(valid_in_pre.sum().item()) == 0:
                del out, pb
                continue

            hp_real = out["hidden_p"][:t_p_real]
            hp_sel = hp_real[valid_in_pre]
            tgt_flat_idx = idx_p_real[valid_in_pre] + 1
            targets = ids.reshape(-1)[tgt_flat_idx]

            logits = F.linear(hp_sel, model.embed.weight).float()
            n_tok = int(targets.numel())
            nll = float(F.cross_entropy(logits, targets, reduction="sum").item())
            total_nll += nll
            total_ce_tokens += n_tok

            if i < kl_batches:
                kl_logits_list.append(logits.to(torch.bfloat16).cpu())

            del out, pb, logits

    prefix_ce = float(total_nll / max(total_ce_tokens, 1))
    prefix_ppl = float(math.exp(min(prefix_ce, 20.0)))

    kl_cpu = torch.cat(kl_logits_list, dim=0) if kl_logits_list else None
    kl_tokens = int(kl_cpu.shape[0]) if kl_cpu is not None else 0

    if bf16_ref_logits is not None and kl_cpu is not None:
        # Compute KL chunked on GPU to avoid large CPU float32 allocation
        kl_sum = 0.0
        chunk = 256
        n_rows = int(kl_cpu.shape[0])
        with torch.no_grad():
            for off in range(0, n_rows, chunk):
                end = min(n_rows, off + chunk)
                ref_g = bf16_ref_logits[off:end].cuda().float()
                stu_g = kl_cpu[off:end].cuda().float()
                p_t = F.softmax(ref_g, dim=-1)
                log_p_s = F.log_softmax(stu_g, dim=-1)
                kl_chunk = (p_t * (p_t.clamp(min=1e-12).log() - log_p_s)).sum(dim=-1).sum().item()
                kl_sum += float(kl_chunk)
        prefix_kl = float(kl_sum / max(n_rows, 1))
    else:
        prefix_kl = 0.0

    if was_training:
        model.train()

    metrics = {
        "prefix_ce_loss": prefix_ce,
        "prefix_perplexity": prefix_ppl,
        "prefix_kl_vs_bf16": prefix_kl,
        "prefix_num_tokens_ce": int(total_ce_tokens),
        "prefix_num_tokens_kl": int(kl_tokens),
    }
    return metrics, (kl_cpu if bf16_ref_logits is None else None)


def _capture_part_a_activations(
    model,
    raw_batch: dict,
    tok: Dict[str, int],
    *,
    pad_action: bool,
    layer_names: List[str],
) -> Dict[str, torch.Tensor]:
    """Capture post-norm input activations X on 1 fixed CRN batch under torch.no_grad()."""
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    act_buf: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def _hk(mod, inp, _out):
            if name in act_buf or not inp or inp[0] is None:
                return
            x = inp[0].detach()
            if isinstance(mod, TELayerNormColumnParallelLinear):
                x = rms_norm(x, mod.layer_norm_weight, eps=1e-6)
            act_buf[name] = x.reshape(-1, x.shape[-1])[:512].cpu()
        return _hk

    for nm in layer_names:
        mod = model.get_submodule(nm)
        hooks.append(mod.register_forward_hook(make_hook(nm)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        pb = pack_batch_pad32(raw_batch, tok, device="cuda", pad_prefix=True, pad_action=pad_action)
        crn_seed = int(raw_batch.get("_crn_seed", 20261211))
        torch.manual_seed(crn_seed)
        torch.cuda.manual_seed_all(crn_seed)
        _ = model(pb)
        del pb

    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return act_buf


def _layer_uses_2d_and_sr(layer_name: str, recipe_name: str, is_annealed_bf16: bool) -> Tuple[bool, bool]:
    """Return (weight_2d, grad_sr) for tensor probes on a monitored Part A layer."""
    if is_annealed_bf16 or recipe_name == "bf16_baseline":
        # Counterfactual 2D NVFP4 probe on BF16 for finite comparability
        return True, False
    if recipe_name in ("te_nvfp4_all_mot_naive_pad32", "te_nvfp4_naive_prefix_vit"):
        if layer_name == "action_preprocessor.w2":
            return True, False
        if recipe_name == "te_nvfp4_naive_prefix_vit" and layer_name.startswith("layers.") and ".a_" in layer_name:
            return True, False
        return False, False
    # sr2d / mixed_scope
    return True, True


def _run_part_a_recipe(
    recipe_name: str,
    data: dict,
    val_batches: List[dict],
    *,
    num_steps: int,
    eval_every: int,
    probe_every: int,
    accum_steps: int = 4,
    seed: int = 20261211,
    bf16_cache_by_step: Optional[Dict[int, dict]] = None,
    bf16_prefix_logits_by_step: Optional[Dict[int, torch.Tensor]] = None,
    cache_path: Optional[str] = None,
) -> Tuple[dict, Optional[Dict[int, dict]], Optional[Dict[int, torch.Tensor]]]:
    ref_pt_path = (cache_path + ".ref.pt") if (cache_path and recipe_name == "bf16_baseline") else None
    if cache_path and os.path.exists(cache_path):
        if recipe_name != "bf16_baseline":
            print(f"[exp6A][{recipe_name}] Loading cached result from {cache_path}", flush=True)
            with open(cache_path) as f:
                return json.load(f), None, None
        elif ref_pt_path and os.path.exists(ref_pt_path):
            print(f"[exp6A][{recipe_name}] Loading cached result + ref tensors from {cache_path}", flush=True)
            with open(cache_path) as f:
                summary = json.load(f)
            refs = torch.load(ref_pt_path, map_location="cpu", weights_only=True)
            return summary, refs["caches"], refs["prefix_logits"]

    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from wall_mcore.training import (
        LambdaLRSchedule,
        _grad_norm_of,
        get_optimizer,
        make_ddp,
        warmup_cosine_lr_lambda,
        walk_optimizers,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, opts, _ = build_walloss_model(data)
    tok = data["tok"]
    ctrl, pad_action, rmeta = _configure_part_a_recipe(model, recipe_name)

    ddp = make_ddp(model, opts, grad_reduce_fp32=True)
    opt, _ = get_optimizer(
        ddp,
        optimizer="adam",
        lr=5e-5,
        weight_decay=1e-8,
        betas=(0.9, 0.95),
        eps=1e-8,
        clip_grad=1.0,
        grad_reduce_fp32=True,
    )
    num_warmup = max(1, int(0.1 * num_steps))
    sched = LambdaLRSchedule(
        opt,
        warmup_cosine_lr_lambda(
            num_warmup=num_warmup,
            num_training=num_steps,
            end_ratio=0.1,
        ),
    )

    # FP32 main_params & pinned flat CPU FP32 shadow for fast ULP-accurate param_update_norm
    main_params = [p for og in walk_optimizers(opt) for g in og.param_groups for p in g["params"]]
    param_shadow = _PinnedParamShadow(main_params, chunk_elems=16_000_000)

    # Deterministic streaming iterator positioned immediately after the 16 val_batches
    epoch = 0
    data["bundle"].set_epoch(epoch)
    train_it = iter(data["bundle"].train_loader)
    for _ in range(len(val_batches)):
        next(train_it)

    def next_stream_batch() -> dict:
        nonlocal epoch, train_it
        try:
            return next(train_it)
        except StopIteration:
            epoch += 1
            data["bundle"].set_epoch(epoch)
            train_it = iter(data["bundle"].train_loader)
            return next(train_it)

    anneal_step = int(rmeta["anneal_from_ratio"] * num_steps) if rmeta["anneal_from_ratio"] else None
    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    out_caches: Dict[int, dict] = {}
    out_prefix_logits: Dict[int, torch.Tensor] = {}

    probe_steps = {1} | {s for s in range(probe_every, num_steps + 1, probe_every)} | {num_steps}
    eval_steps = {0} | {s for s in range(eval_every, num_steps + 1, eval_every)} | {num_steps}

    def run_eval_at(step_idx: int, phase_str: str) -> None:
        rng_st = _save_rng_state()
        try:
            ref_k = bf16_cache_by_step.get(step_idx) if bf16_cache_by_step else None
            mk, ck = evaluate_walloss_crn(
                model,
                val_batches,
                tok,
                pad_prefix=True,
                pad_action=pad_action,
                ref_cache=ref_k,
                ode_batches=4,
            )
            ref_plog = bf16_prefix_logits_by_step.get(step_idx) if bf16_prefix_logits_by_step else None
            pm, pk_cpu = _eval_prefix_lm_probe(
                model,
                val_batches,
                tok,
                pad_prefix=True,
                pad_action=pad_action,
                bf16_ref_logits=ref_plog,
                kl_batches=4,
            )
            if recipe_name == "bf16_baseline":
                out_caches[step_idx] = ck
                if pk_cpu is not None:
                    out_prefix_logits[step_idx] = pk_cpu
            rec_eval = {"step": step_idx, "phase": phase_str, **mk, **pm}
            eval_history.append(rec_eval)
            print(
                f"[exp6A][{recipe_name:29s}] eval step={step_idx:4d}/{num_steps} "
                f"flow={mk['flow_loss']:.5f} v_hi={mk['v_mse_by_t_bucket']['t_075_100']:.4f} "
                f"ode_l2={mk['ode_10step_l2_vs_bf16']:.5f} p_ce={pm['prefix_ce_loss']:.4f} "
                f"p_kl={pm['prefix_kl_vs_bf16']:.5f}",
                flush=True,
            )
        finally:
            _restore_rng_state(rng_st)

    run_eval_at(0, "bf16" if recipe_name == "bf16_baseline" else "nvfp4")

    data_hasher = hashlib.sha256()
    clean_step_times: List[float] = []
    batch_size = int(val_batches[0]["action_chunk"].shape[0])

    for step in range(1, num_steps + 1):
        if anneal_step is not None and step == anneal_step + 1:
            for h in ctrl["handles"]:
                h.enabled = False
            ctrl["state"]["enabled"] = False
            print(f"[exp6A][{recipe_name}] Switching to BF16 cool-down at step {step}", flush=True)

        in_anneal = anneal_step is not None and step > anneal_step
        phase_str = "bf16" if recipe_name == "bf16_baseline" else ("bf16_anneal" if in_anneal else "nvfp4")
        cur_lr = float(sched.get_last_lr()[0])

        step_raw_batches = [next_stream_batch() for _ in range(accum_steps)]
        step_real_tokens = 0
        step_ids_sum = 0
        step_act_sum = 0.0
        for rb in step_raw_batches:
            step_real_tokens += int(rb["attention_mask"].sum().item())
            isum, asum = _batch_checksum(rb)
            step_ids_sum += isum
            step_act_sum += asum
        data_hasher.update(f"{step}:{step_ids_sum}:{step_act_sum:.6f};".encode())

        is_probe = step in probe_steps
        gw_snapshot: Dict[str, torch.Tensor] = {}

        torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        ddp.zero_grad_buffer()
        opt.zero_grad()
        step_loss_acc = 0.0

        for m, raw_b in enumerate(step_raw_batches):
            pb = pack_batch_pad32(raw_b, tok, device="cuda", pad_prefix=True, pad_action=pad_action)
            mb_seed = seed + 50000 + step * 16 + m
            torch.manual_seed(mb_seed)
            torch.cuda.manual_seed_all(mb_seed)
            with (contextlib.nullcontext() if m == accum_steps - 1 else ddp.no_sync()):
                out = ddp(pb)
                loss = out["loss"] / float(accum_steps)
                loss.backward()
            step_loss_acc += float(out["flow_loss"].detach().item()) / float(accum_steps)
            del out, loss, pb

        finalize_model_grads([ddp])

        t_snap = 0.0
        if is_probe:
            t_s0 = time.perf_counter()
            for nm in PART_A_MONITORED_LAYERS:
                w = model.get_submodule(nm).weight
                mg = getattr(w, "main_grad", None)
                if mg is None:
                    mg = w.grad
                if mg is not None:
                    gw_snapshot[nm] = mg.detach().cpu().clone()
            t_snap = time.perf_counter() - t_s0

        opt_ret = opt.step()
        grad_norm = _grad_norm_of(opt_ret)
        sched.step()
        torch.cuda.synchronize()
        step_time_sec = max(1e-6, (time.perf_counter() - t_step0) - t_snap)

        # Strictly outside step_time_sec timer: FP32 main_params update norm
        upd_norm, upd_ratio = param_shadow.step_norm_and_update()

        if step > 5 and not is_probe:
            clean_step_times.append(step_time_sec)

        samples_in_step = batch_size * accum_steps
        finite_ok = bool(
            math.isfinite(step_loss_acc)
            and math.isfinite(grad_norm)
            and math.isfinite(upd_norm)
        )

        per_step.append(
            {
                "step": step,
                "lr": cur_lr,
                "phase": phase_str,
                "train_total_loss": float(step_loss_acc),
                "train_ce_loss": None,
                "train_flow_loss": float(step_loss_acc),
                "grad_norm": float(grad_norm),
                "was_clipped": bool(grad_norm > 1.0) if math.isfinite(grad_norm) else False,
                "param_update_norm": float(upd_norm),
                "update_to_weight_ratio": float(upd_ratio),
                "step_time_sec": float(step_time_sec),
                "samples_per_sec": float(samples_in_step / step_time_sec),
                "tokens_per_sec": float(step_real_tokens / step_time_sec),
                "finite_ok": finite_ok,
            }
        )

        # Periodic tensor probe (strictly outside timer and RNG-isolated)
        if is_probe:
            rng_st = _save_rng_state()
            try:
                act_map = _capture_part_a_activations(
                    model,
                    val_batches[0],
                    tok,
                    pad_action=pad_action,
                    layer_names=PART_A_MONITORED_LAYERS,
                )
                layer_probe_dict = {}
                for nm in PART_A_MONITORED_LAYERS:
                    w = model.get_submodule(nm).weight
                    w2d, gsr = _layer_uses_2d_and_sr(nm, recipe_name, in_anneal)
                    layer_probe_dict[nm] = _probe_tensor_triplet(
                        weight=w,
                        act=act_map.get(nm),
                        grad=gw_snapshot.get(nm),
                        weight_2d=w2d,
                        grad_sr=gsr,
                    )
                tensor_probes.append(
                    {
                        "step": step,
                        "phase": phase_str,
                        "step_data_checksum": {"ids_sum": step_ids_sum, "act_sum": step_act_sum},
                        "summary": _summarize_probe_layers(layer_probe_dict),
                        "layers": layer_probe_dict,
                    }
                )
                del act_map, gw_snapshot
            finally:
                _restore_rng_state(rng_st)

        if step in eval_steps:
            run_eval_at(step, phase_str)

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    if not clean_step_times:
        clean_step_times = [r["step_time_sec"] for r in per_step]
    mean_step_sec = float(np.mean(clean_step_times))
    median_step_sec = float(np.median(clean_step_times))
    clean_sps = [
        per_step[i]["samples_per_sec"]
        for i in range(len(per_step))
        if per_step[i]["step"] > 5 and per_step[i]["step"] not in probe_steps
    ] or [r["samples_per_sec"] for r in per_step]
    clean_tps = [
        per_step[i]["tokens_per_sec"]
        for i in range(len(per_step))
        if per_step[i]["step"] > 5 and per_step[i]["step"] not in probe_steps
    ] or [r["tokens_per_sec"] for r in per_step]

    stab = _compute_stability_summary(per_step, num_steps)
    # ODE ratio step 1200 vs step ~300
    ev_by_step = {e["step"]: e for e in eval_history}
    step_early = 300 if 300 in ev_by_step else sorted(ev_by_step.keys())[min(1, len(ev_by_step) - 1)]
    ode_early = float(ev_by_step[step_early]["ode_10step_l2_vs_bf16"])
    ode_final = float(eval_history[-1]["ode_10step_l2_vs_bf16"])
    stab["ode_l2_step_early_ref"] = step_early
    stab["ode_l2_ratio_final_vs_early"] = (
        float(ode_final / max(ode_early, 1e-12)) if ode_early > 1e-9 else 1.0
    )

    summary = {
        "recipe": recipe_name,
        "meta": rmeta,
        "pad_action": pad_action,
        "num_steps": num_steps,
        "all_finite": stab["all_finite"],
        "peak_vram_mib": peak_vram_mib,
        "mean_step_sec": mean_step_sec,
        "median_step_sec": median_step_sec,
        "mean_samples_per_sec": float(np.mean(clean_sps)),
        "mean_tokens_per_sec": float(np.mean(clean_tps)),
        "clip_fraction": stab["clip_fraction"],
        "late_clip_fraction": stab["late_clip_fraction"],
        "max_grad_norm": stab["max_grad_norm"],
        "mean_param_update_norm": float(np.mean([r["param_update_norm"] for r in per_step])),
        "mean_update_to_weight_ratio": float(np.mean([r["update_to_weight_ratio"] for r in per_step])),
        "data_order_checksum": data_hasher.hexdigest(),
        "stability_summary": stab,
        "final_eval": eval_history[-1],
        "eval_history": eval_history,
        "tensor_probes": tensor_probes,
        "per_step": per_step,
    }

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(summary, f)
        if ref_pt_path:
            torch.save({"caches": out_caches, "prefix_logits": out_prefix_logits}, ref_pt_path)

    param_shadow.close()
    cleanup_cuda(param_shadow, main_params, sched, opt, ddp, model)
    return (
        summary,
        (out_caches if recipe_name == "bf16_baseline" else None),
        (out_prefix_logits if recipe_name == "bf16_baseline" else None),
    )


def _annotate_part_a_gaps(recipes: Dict[str, dict]) -> None:
    bf_by_step = {e["step"]: e for e in recipes["bf16_baseline"]["eval_history"]}
    bf_final = recipes["bf16_baseline"]["final_eval"]
    for summary in recipes.values():
        for ev in summary["eval_history"]:
            bf_e = bf_by_step.get(ev["step"], bf_final)
            ev["delta_flow_loss"] = ev["flow_loss"] - bf_e["flow_loss"]
            ev["rel_flow_loss_gap"] = ev["delta_flow_loss"] / max(bf_e["flow_loss"], 1e-12)
            ev["delta_v_mse_overall"] = ev["v_mse_overall"] - bf_e["v_mse_overall"]
            ev["rel_v_mse_overall_gap"] = ev["delta_v_mse_overall"] / max(bf_e["v_mse_overall"], 1e-12)
            ev["delta_v_mse_high_t"] = (
                ev["v_mse_by_t_bucket"]["t_075_100"] - bf_e["v_mse_by_t_bucket"]["t_075_100"]
            )
            ev["rel_v_mse_high_t_gap"] = ev["delta_v_mse_high_t"] / max(
                bf_e["v_mse_by_t_bucket"]["t_075_100"], 1e-12
            )
            ev["delta_prefix_ce_loss"] = ev["prefix_ce_loss"] - bf_e["prefix_ce_loss"]
            ev["rel_prefix_ce_gap"] = ev["delta_prefix_ce_loss"] / max(bf_e["prefix_ce_loss"], 1e-12)
            ev["delta_ode_mae_vs_gt"] = ev["ode_10step_mae_vs_gt"] - bf_e["ode_10step_mae_vs_gt"]

        fe = summary["final_eval"]
        summary["final_gaps_vs_bf16"] = {
            "delta_flow_loss": fe["delta_flow_loss"],
            "rel_flow_loss_gap": fe["rel_flow_loss_gap"],
            "delta_v_mse_overall": fe["delta_v_mse_overall"],
            "rel_v_mse_overall_gap": fe["rel_v_mse_overall_gap"],
            "delta_v_mse_high_t": fe["delta_v_mse_high_t"],
            "rel_v_mse_high_t_gap": fe["rel_v_mse_high_t_gap"],
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
            "ode_10step_rel_l2_vs_bf16": fe["ode_10step_rel_l2_vs_bf16"],
            "ode_10step_mae_vs_gt_delta": fe["delta_ode_mae_vs_gt"],
            "delta_prefix_ce_loss": fe["delta_prefix_ce_loss"],
            "rel_prefix_ce_gap": fe["rel_prefix_ce_gap"],
            "prefix_kl_vs_bf16": fe["prefix_kl_vs_bf16"],
        }


# ---------------------------------------------------------------------------
# Part B: DualHeadProxyModel (CE + Flow) Long-Horizon Helpers
# ---------------------------------------------------------------------------
class _NVFP4MSEdenFn(torch.autograd.Function):
    """Simulated 3-GEMM NVFP4 linear with Wgrad Hadamard rotation and MS-EDEN
    unbiased projection-gain correction gamma = <X, Q(X)> / ||Q(X)||^2.
    """

    @staticmethod
    def _quant_1d_ms_eden(x: torch.Tensor, *, stochastic_rounding: bool = False) -> torch.Tensor:
        q = nvfp4_quantize_1d(x, block_size=16, stochastic_rounding=stochastic_rounding)
        xf = x.float()
        qf = q.float()
        num = (xf * qf).sum(dim=-1, keepdim=True)
        den = (qf * qf).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        gamma = (num / den).clamp(0.85, 1.15)
        return (qf * gamma).to(x.dtype)

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, enabled: bool) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if enabled:
            xq = _NVFP4MSEdenFn._quant_1d_ms_eden(x_2d, stochastic_rounding=False)
            wq = nvfp4_quantize_2d(weight)
            out_2d = torch.matmul(xq.float(), wq.float().t()).to(x.dtype)
        else:
            out_2d = torch.matmul(x_2d, weight.t())
        ctx.save_for_backward(x_2d, weight)
        ctx.x_shape = x.shape
        ctx.enabled = enabled
        return out_2d.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        d_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if ctx.enabled:
            dq = _NVFP4MSEdenFn._quant_1d_ms_eden(d_2d, stochastic_rounding=True)
            wq = nvfp4_quantize_2d(weight)
            gx_2d = torch.matmul(dq.float(), wq.float()).to(x_2d.dtype)

            dt = d_2d.t().contiguous()
            xt = x_2d.t().contiguous()
            dt_rot, s_w, _ = apply_block_hadamard(dt, group_size=16, random_signs=False)
            xt_rot, _, _ = apply_block_hadamard(xt, group_size=16, random_signs=False, signs=s_w)
            dtq_rot = _NVFP4MSEdenFn._quant_1d_ms_eden(dt_rot, stochastic_rounding=True)
            xtq_rot = _NVFP4MSEdenFn._quant_1d_ms_eden(xt_rot, stochastic_rounding=False)
            gw = torch.matmul(dtq_rot.float(), xtq_rot.float().t()).to(weight.dtype)
        else:
            gx_2d = torch.matmul(d_2d.float(), weight.float()).to(x_2d.dtype)
            gw = torch.matmul(d_2d.t().float(), x_2d.float()).to(weight.dtype)
        return gx_2d.reshape(ctx.x_shape), gw, None


def _patch_dual_head_ms_eden(model: DualHeadProxyModel, state: dict) -> None:
    for blk in model.blocks:
        for sub_nm in ("qkv", "proj", "fc1", "fc2"):
            sub = getattr(blk, sub_nm)
            if isinstance(sub, NVFP4SimulatedLinear):
                def mk_fwd(mod):
                    def _fwd(x):
                        return _NVFP4MSEdenFn.apply(x, mod.weight, state["enabled"])
                    return _fwd
                sub.forward = mk_fwd(sub)


def _set_dual_head_quant_enabled(model: DualHeadProxyModel, enabled: bool) -> None:
    for blk in model.blocks:
        for sub_nm in ("qkv", "proj", "fc1", "fc2"):
            sub = getattr(blk, sub_nm)
            if isinstance(sub, NVFP4SimulatedLinear):
                sub.cfg = NVFP4GemmConfig(
                    quant_fprop=enabled,
                    quant_act=enabled,
                    quant_dgrad=enabled,
                    quant_wgrad=enabled,
                    weight_2d=sub.cfg.weight_2d,
                    grad_sr=sub.cfg.grad_sr,
                    rht_wgrad=sub.cfg.rht_wgrad,
                    random_rht=sub.cfg.random_rht,
                )


def _part_b_recipe_meta(mode: str, num_steps: int) -> Dict[str, Any]:
    """Build deterministic metadata dict for a Part B DualHeadProxyModel recipe."""
    anneal_step = int(0.8 * num_steps)
    is_annealed = mode in ("mixed_rht_annealed", "mixed_rht_ms_eden_annealed")
    anneal_ratio = 0.8 if is_annealed else None
    anneal_start_step = (anneal_step + 1) if is_annealed else None

    if mode == "bf16":
        return {
            "description": "Unquantized BF16 reference (4-layer DualHeadProxyModel; float32 embeddings and heads)",
            "precision": "bf16",
            "quantized_layers_count": 0,
            "weight_2d": True,
            "grad_sr": False,
            "rht_wgrad": 0,
            "ms_eden_correction": False,
            "scope": "none (BF16)",
            "anneal_from_ratio": None,
            "anneal_start_step": None,
        }
    if mode == "naive":
        return {
            "description": "Naive NVFP4: 1D block-16 RTN weights/activations/gradients across 16 block linears and quantized embeddings",
            "precision": "nvfp4",
            "quantized_layers_count": 16,
            "weight_2d": False,
            "grad_sr": False,
            "rht_wgrad": 0,
            "ms_eden_correction": False,
            "scope": "all_blocks_16_plus_embed (1D RTN, no RHT)",
            "anneal_from_ratio": None,
            "anneal_start_step": None,
        }
    if mode == "sr2d":
        return {
            "description": "SR+2D NVFP4: 2D 16x16 weight quantization + stochastic rounding on gradients + quantized embeddings, no Wgrad RHT",
            "precision": "nvfp4",
            "quantized_layers_count": 16,
            "weight_2d": True,
            "grad_sr": True,
            "rht_wgrad": 0,
            "ms_eden_correction": False,
            "scope": "all_blocks_16_plus_embed (2D weight + SR grad, no RHT)",
            "anneal_from_ratio": None,
            "anneal_start_step": None,
        }
    if mode == "mixed_rht":
        return {
            "description": "Mixed RHT NVFP4: 2D weight + SR grad + deterministic block-16 Wgrad Hadamard rotation across 16 block linears; float32 embeddings and heads",
            "precision": "nvfp4_mixed",
            "quantized_layers_count": 16,
            "weight_2d": True,
            "grad_sr": True,
            "rht_wgrad": 16,
            "ms_eden_correction": False,
            "scope": "all_blocks_16_protect_embed_heads (2D weight + SR grad + deterministic Wgrad RHT-16)",
            "anneal_from_ratio": None,
            "anneal_start_step": None,
        }
    if mode == "mixed_rht_annealed":
        return {
            "description": (
                f"R2 Lever A: Mixed RHT NVFP4 for steps 1..{anneal_step} with final 20% BF16 cool-down "
                f"starting at step {anneal_start_step}"
            ),
            "precision": "nvfp4_mixed_annealed",
            "quantized_layers_count": 16,
            "weight_2d": True,
            "grad_sr": True,
            "rht_wgrad": 16,
            "ms_eden_correction": False,
            "scope": "all_blocks_16_protect_embed_heads (2D weight + SR grad + deterministic Wgrad RHT-16, final 20% BF16 cool-down)",
            "anneal_from_ratio": anneal_ratio,
            "anneal_start_step": anneal_start_step,
        }
    if mode == "mixed_rht_ms_eden_annealed":
        return {
            "description": (
                f"R2 Lever B: Mixed RHT NVFP4 with unbiased MS-EDEN projection-gain correction for steps 1..{anneal_step} "
                f"and final 20% BF16 cool-down starting at step {anneal_start_step}"
            ),
            "precision": "nvfp4_mixed_ms_eden_annealed",
            "quantized_layers_count": 16,
            "weight_2d": True,
            "grad_sr": True,
            "rht_wgrad": 16,
            "ms_eden_correction": True,
            "scope": "all_blocks_16_protect_embed_heads (2D weight + SR grad + deterministic Wgrad RHT-16 + MS-EDEN, final 20% BF16 cool-down)",
            "anneal_from_ratio": anneal_ratio,
            "anneal_start_step": anneal_start_step,
        }
    raise ValueError(f"Unknown Part B mode: {mode}")


def _run_part_b_recipe(
    mode: str,
    val_set: List[tuple],
    *,
    num_steps: int,
    eval_every: int,
    probe_every: int,
    seed: int = 20261211,
    bf16_caches: Optional[Dict[int, dict]] = None,
    cache_path: Optional[str] = None,
) -> Tuple[dict, Optional[Dict[int, dict]]]:
    ref_pt_path = (cache_path + ".ref.pt") if (cache_path and mode == "bf16") else None
    if cache_path and os.path.exists(cache_path):
        if mode != "bf16":
            print(f"[exp6B][{mode}] Loading cached result from {cache_path}", flush=True)
            with open(cache_path) as f:
                summary = json.load(f)
            summary.setdefault("meta", _part_b_recipe_meta(mode, num_steps))
            return summary, None
        elif ref_pt_path and os.path.exists(ref_pt_path):
            print(f"[exp6B][{mode}] Loading cached result + ref tensors from {cache_path}", flush=True)
            with open(cache_path) as f:
                summary = json.load(f)
            summary.setdefault("meta", _part_b_recipe_meta(mode, num_steps))
            refs = torch.load(ref_pt_path, map_location="cpu", weights_only=True)
            return summary, refs["caches"]

    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base_mode = "mixed_rht" if mode in ("mixed_rht_annealed", "mixed_rht_ms_eden_annealed") else mode
    anneal_step = int(0.8 * num_steps) if mode in ("mixed_rht_annealed", "mixed_rht_ms_eden_annealed") else None

    model = DualHeadProxyModel(quant_mode=base_mode).to(device)
    ms_eden_state = {"enabled": mode == "mixed_rht_ms_eden_annealed"}
    if mode == "mixed_rht_ms_eden_annealed":
        _patch_dual_head_ms_eden(model, ms_eden_state)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=3e-5)

    # FP32 shadow copy of model params for param_update_norm
    params_list = [p for p in model.parameters() if p.requires_grad]
    param_shadow = _PinnedParamShadow(params_list, chunk_elems=16_000_000)

    eval_steps = {0} | {s for s in range(eval_every, num_steps + 1, eval_every)} | {num_steps}
    probe_steps = {1} | {s for s in range(probe_every, num_steps + 1, probe_every)} | {num_steps}
    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    out_caches: Dict[int, dict] = {}

    def eval_dual_at(step_idx: int, phase_str: str) -> None:
        rng_st = _save_rng_state()
        try:
            was_tr = model.training
            model.eval()
            ce_list, x_list, v_preds, v_tgts, t_list, logits_list, ode_preds = [], [], [], [], [], [], []
            with torch.no_grad():
                for x_tok, x_1, t, eps in val_set:
                    t_exp = t.view(-1, 1, 1)
                    x_t = (1.0 - t_exp) * eps + t_exp * x_1
                    v_tgt = x_1 - eps
                    logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
                    ce_list.append(
                        float(F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1)).item())
                    )
                    x_pred = (1.0 - t_exp) * v_pred + x_t
                    x_list.append(float(F.mse_loss(x_pred, x_1).item()))
                    v_preds.append(v_pred.cpu())
                    v_tgts.append(v_tgt.cpu())
                    t_list.append(t.cpu())
                    logits_list.append(logits.cpu())

                    xt_ode = eps.clone()
                    ts = torch.linspace(0.0, 0.999, 11, device=device)
                    for k in range(10):
                        dt = float((ts[k + 1] - ts[k]).item())
                        _, vk = model.forward_dual(x_tok[:, :-1], xt_ode, ts[k].expand(x_1.shape[0]))
                        xt_ode = xt_ode + dt * vk
                    ode_preds.append(xt_ode.cpu())

            vp_all = torch.cat(v_preds, dim=0)
            vt_all = torch.cat(v_tgts, dim=0)
            t_all = torch.cat(t_list, dim=0)
            lg_all = torch.cat(logits_list, dim=0)
            ode_all = torch.cat(ode_preds, dim=0)

            v_mse_all = float((vp_all - vt_all).pow(2).mean().item())
            hi = t_all >= 0.75
            v_mse_hi = float((vp_all[hi] - vt_all[hi]).pow(2).mean().item())
            ce_mean = float(np.mean(ce_list))
            x_mean = float(np.mean(x_list))
            tot_mean = float(ce_mean + 2.0 * x_mean)

            if mode == "bf16":
                out_caches[step_idx] = {
                    "logits": lg_all.to(torch.bfloat16),
                    "v": vp_all,
                    "ode": ode_all,
                }
                kl_vs_bf16 = 0.0
                v_cos = 1.0
                ode_l2 = 0.0
            else:
                ref = bf16_caches[step_idx]
                p_t = F.softmax(ref["logits"].float(), dim=-1)
                log_p_s = F.log_softmax(lg_all.float(), dim=-1)
                kl_vs_bf16 = float((p_t * (p_t.clamp(min=1e-12).log() - log_p_s)).sum(dim=-1).mean().item())
                v_cos = float(
                    F.cosine_similarity(
                        vp_all.reshape(vp_all.shape[0], -1),
                        ref["v"].reshape(vp_all.shape[0], -1),
                        dim=-1,
                    )
                    .mean()
                    .item()
                )
                ode_l2 = float((ode_all - ref["ode"]).pow(2).mean().sqrt().item())

            ev = {
                "step": step_idx,
                "phase": phase_str,
                "total_loss": tot_mean,
                "ce_loss": ce_mean,
                "perplexity": float(math.exp(min(ce_mean, 20.0))),
                "kl_div_vs_bf16": kl_vs_bf16,
                "flow_x_loss": x_mean,
                "v_mse_overall": v_mse_all,
                "v_mse_t_ge_075": v_mse_hi,
                "v_cos_vs_bf16": v_cos,
                "ode_10step_l2_vs_bf16": ode_l2,
            }
            eval_history.append(ev)
            print(
                f"[exp6B][{mode:18s}] eval step={step_idx:4d}/{num_steps} "
                f"ce={ce_mean:.4f} x_loss={x_mean:.5f} v_hi={v_mse_hi:.4f} ode_l2={ode_l2:.5f}",
                flush=True,
            )
            if was_tr:
                model.train()
        finally:
            _restore_rng_state(rng_st)

    eval_dual_at(0, "bf16" if mode == "bf16" else "nvfp4")

    g_tr = torch.Generator(device=device).manual_seed(seed + 100)
    data_hasher = hashlib.sha256()
    clean_step_times: List[float] = []

    for step in range(1, num_steps + 1):
        if anneal_step is not None and step == anneal_step + 1:
            _set_dual_head_quant_enabled(model, False)
            ms_eden_state["enabled"] = False
            print(f"[exp6B][{mode}] Switching to BF16 cool-down at step {step}", flush=True)

        in_anneal = anneal_step is not None and step > anneal_step
        phase_str = "bf16" if mode == "bf16" else ("bf16_anneal" if in_anneal else "nvfp4")
        cur_lr = float(opt.param_groups[0]["lr"])

        x_tok, x_1, t, eps = _sample_dual_batch(g_tr, 32, device=device, stratified_t=False)
        tok_sum = int(x_tok.sum().item())
        x1_sum = float(x_1.double().sum().item())
        data_hasher.update(f"{step}:{tok_sum}:{x1_sum:.6f};".encode())

        t_exp = t.view(-1, 1, 1)
        x_t = (1.0 - t_exp) * eps + t_exp * x_1
        is_probe = step in probe_steps
        gw_snapshot: Dict[str, torch.Tensor] = {}

        torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
        ce_loss = F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1))
        x_pred = (1.0 - t_exp) * v_pred + x_t
        x_loss = F.mse_loss(x_pred, x_1)
        loss = ce_loss + 2.0 * x_loss
        loss.backward()

        t_snap = 0.0
        if is_probe:
            t_s0 = time.perf_counter()
            for nm in PART_B_MONITORED_LAYERS:
                w = model.get_submodule(nm).weight
                if w.grad is not None:
                    gw_snapshot[nm] = w.grad.detach().cpu().clone()
            t_snap = time.perf_counter() - t_s0

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norm = float(grad_norm_t.item())
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        step_time_sec = max(1e-6, (time.perf_counter() - t_step0) - t_snap)

        upd_norm, upd_ratio = param_shadow.step_norm_and_update()

        if step > 5 and not is_probe:
            clean_step_times.append(step_time_sec)

        tot_val = float(loss.detach().item())
        ce_val = float(ce_loss.detach().item())
        x_val = float(x_loss.detach().item())
        finite_ok = bool(math.isfinite(tot_val) and math.isfinite(grad_norm) and math.isfinite(upd_norm))
        tokens_in_step = int(x_tok.shape[0] * ((x_tok.shape[1] - 1) + model.act_horizon))

        per_step.append(
            {
                "step": step,
                "lr": cur_lr,
                "phase": phase_str,
                "train_total_loss": tot_val,
                "train_ce_loss": ce_val,
                "train_flow_loss": x_val,
                "grad_norm": grad_norm,
                "was_clipped": bool(grad_norm > 1.0) if math.isfinite(grad_norm) else False,
                "param_update_norm": float(upd_norm),
                "update_to_weight_ratio": float(upd_ratio),
                "step_time_sec": float(step_time_sec),
                "samples_per_sec": float(x_tok.shape[0] / step_time_sec),
                "tokens_per_sec": float(tokens_in_step / step_time_sec),
                "finite_ok": finite_ok,
            }
        )

        if is_probe:
            rng_st = _save_rng_state()
            try:
                act_buf: Dict[str, torch.Tensor] = {}
                hooks = []
                for nm in PART_B_MONITORED_LAYERS:
                    mod = model.get_submodule(nm)

                    def mk_hk(name):
                        def _hk(_m, inp, _o):
                            if name not in act_buf and inp and inp[0] is not None:
                                act_buf[name] = inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu()
                        return _hk

                    hooks.append(mod.register_forward_hook(mk_hk(nm)))

                xt0, x10, t0, eps0 = val_set[0]
                t0_exp = t0.view(-1, 1, 1)
                x_t0 = (1.0 - t0_exp) * eps0 + t0_exp * x10
                model.eval()
                with torch.no_grad():
                    _ = model.forward_dual(xt0[:, :-1], x_t0, t0)
                model.train()
                for h in hooks:
                    h.remove()

                w2d = base_mode in ("bf16", "sr2d", "mixed_rht")
                gsr = base_mode in ("sr2d", "mixed_rht")
                if in_anneal:
                    w2d, gsr = True, False
                layer_probe_dict = {}
                for nm in PART_B_MONITORED_LAYERS:
                    w = model.get_submodule(nm).weight
                    layer_probe_dict[nm] = _probe_tensor_triplet(
                        weight=w,
                        act=act_buf.get(nm),
                        grad=gw_snapshot.get(nm),
                        weight_2d=w2d,
                        grad_sr=gsr,
                    )
                tensor_probes.append(
                    {
                        "step": step,
                        "phase": phase_str,
                        "step_data_checksum": {"tok_sum": tok_sum, "x1_sum": x1_sum},
                        "summary": _summarize_probe_layers(layer_probe_dict),
                        "layers": layer_probe_dict,
                    }
                )
            finally:
                _restore_rng_state(rng_st)

        if step in eval_steps:
            eval_dual_at(step, phase_str)

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    if not clean_step_times:
        clean_step_times = [r["step_time_sec"] for r in per_step]
    clean_sps = [
        per_step[i]["samples_per_sec"]
        for i in range(len(per_step))
        if per_step[i]["step"] > 5 and per_step[i]["step"] not in probe_steps
    ] or [r["samples_per_sec"] for r in per_step]
    clean_tps = [
        per_step[i]["tokens_per_sec"]
        for i in range(len(per_step))
        if per_step[i]["step"] > 5 and per_step[i]["step"] not in probe_steps
    ] or [r["tokens_per_sec"] for r in per_step]

    stab = _compute_stability_summary(per_step, num_steps)
    summary = {
        "recipe": mode,
        "meta": _part_b_recipe_meta(mode, num_steps),
        "num_steps": num_steps,
        "all_finite": stab["all_finite"],
        "peak_vram_mib": peak_vram_mib,
        "mean_step_sec": float(np.mean(clean_step_times)),
        "median_step_sec": float(np.median(clean_step_times)),
        "mean_samples_per_sec": float(np.mean(clean_sps)),
        "mean_tokens_per_sec": float(np.mean(clean_tps)),
        "clip_fraction": stab["clip_fraction"],
        "late_clip_fraction": stab["late_clip_fraction"],
        "max_grad_norm": stab["max_grad_norm"],
        "mean_param_update_norm": float(np.mean([r["param_update_norm"] for r in per_step])),
        "mean_update_to_weight_ratio": float(np.mean([r["update_to_weight_ratio"] for r in per_step])),
        "data_order_checksum": data_hasher.hexdigest(),
        "stability_summary": stab,
        "final_eval": eval_history[-1],
        "eval_history": eval_history,
        "tensor_probes": tensor_probes,
        "per_step": per_step,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(summary, f)
        if ref_pt_path:
            torch.save({"caches": out_caches}, ref_pt_path)

    param_shadow.close()
    cleanup_cuda(param_shadow, params_list, sched, opt, model)
    return summary, (out_caches if mode == "bf16" else None)


def _annotate_part_b_gaps(recipes: Dict[str, dict]) -> None:
    bf_by_step = {e["step"]: e for e in recipes["bf16"]["eval_history"]}
    bf_final = recipes["bf16"]["final_eval"]
    for summary in recipes.values():
        for ev in summary["eval_history"]:
            bf_e = bf_by_step.get(ev["step"], bf_final)
            ev["delta_total_loss"] = ev["total_loss"] - bf_e["total_loss"]
            ev["rel_total_loss_gap"] = ev["delta_total_loss"] / max(bf_e["total_loss"], 1e-12)
            ev["delta_ce"] = ev["ce_loss"] - bf_e["ce_loss"]
            ev["rel_ce_gap"] = ev["delta_ce"] / max(bf_e["ce_loss"], 1e-12)
            ev["delta_x_loss"] = ev["flow_x_loss"] - bf_e["flow_x_loss"]
            ev["rel_x_loss_gap"] = ev["delta_x_loss"] / max(bf_e["flow_x_loss"], 1e-12)
            ev["delta_v_mse_high_t"] = ev["v_mse_t_ge_075"] - bf_e["v_mse_t_ge_075"]
            ev["rel_v_mse_high_t_gap"] = ev["delta_v_mse_high_t"] / max(bf_e["v_mse_t_ge_075"], 1e-12)

        fe = summary["final_eval"]
        summary["final_gaps_vs_bf16"] = {
            "delta_total_loss": fe["delta_total_loss"],
            "rel_total_loss_gap": fe["rel_total_loss_gap"],
            "delta_ce": fe["delta_ce"],
            "rel_ce_gap": fe["rel_ce_gap"],
            "kl_div_vs_bf16": fe["kl_div_vs_bf16"],
            "delta_x_loss": fe["delta_x_loss"],
            "rel_x_loss_gap": fe["rel_x_loss_gap"],
            "delta_v_mse_high_t": fe["delta_v_mse_high_t"],
            "rel_v_mse_high_t_gap": fe["rel_v_mse_high_t_gap"],
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
        }


# ---------------------------------------------------------------------------
# R2 Trigger Gate Evaluation & First-Principles Diagnostics
# ---------------------------------------------------------------------------
def _evaluate_r2_triggers(part_a_recipes: Dict[str, dict], part_b_recipes: Dict[str, dict]) -> dict:
    sr2d_a = part_a_recipes["te_nvfp4_sr2d_prefix_vit"]
    stab_a = sr2d_a["stability_summary"]
    gaps_a = sr2d_a["final_gaps_vs_bf16"]

    t1_a = (
        (not sr2d_a["all_finite"])
        or (stab_a["late_spike_count_gt_2x"] > 0)
        or (stab_a["late_clip_fraction"] > 0.25)
    )
    t2_a = (
        (gaps_a["rel_flow_loss_gap"] > 0.020)
        or (gaps_a["rel_v_mse_high_t_gap"] > 0.025)
        or (stab_a["ode_l2_ratio_final_vs_early"] > 1.25)
    )

    mr_b = part_b_recipes["mixed_rht"]
    stab_b = mr_b["stability_summary"]
    gaps_b = mr_b["final_gaps_vs_bf16"]

    t1_b = (
        (not mr_b["all_finite"])
        or (stab_b["late_spike_count_gt_2x"] > 0)
        or (stab_b["late_clip_fraction"] > 0.25)
    )
    t2_b = (
        (gaps_b["rel_ce_gap"] > 0.010)
        or (gaps_b["rel_x_loss_gap"] > 0.050)
        or (gaps_b["rel_v_mse_high_t_gap"] > 0.025)
    )

    return {
        "any_triggered": bool(t1_a or t2_a or t1_b or t2_b),
        "part_a_te_nvfp4_sr2d_prefix_vit": {
            "t1_instability": bool(t1_a),
            "t2_widening_or_persistent_gap": bool(t2_a),
            "all_finite": sr2d_a["all_finite"],
            "late_spike_count_gt_2x": stab_a["late_spike_count_gt_2x"],
            "late_clip_fraction": stab_a["late_clip_fraction"],
            "rel_flow_loss_gap": gaps_a["rel_flow_loss_gap"],
            "rel_v_mse_high_t_gap": gaps_a["rel_v_mse_high_t_gap"],
            "ode_l2_ratio_final_vs_early": stab_a["ode_l2_ratio_final_vs_early"],
        },
        "part_b_mixed_rht": {
            "t1_instability": bool(t1_b),
            "t2_widening_or_persistent_gap": bool(t2_b),
            "all_finite": mr_b["all_finite"],
            "late_spike_count_gt_2x": stab_b["late_spike_count_gt_2x"],
            "late_clip_fraction": stab_b["late_clip_fraction"],
            "rel_ce_gap": gaps_b["rel_ce_gap"],
            "rel_x_loss_gap": gaps_b["rel_x_loss_gap"],
            "rel_v_mse_high_t_gap": gaps_b["rel_v_mse_high_t_gap"],
        },
    }


def _build_first_principles_diagnostics(
    part_a_recipes: Dict[str, dict],
    part_b_recipes: Dict[str, dict],
) -> dict:
    """Automated first-principles comparison of late-stage variance floor, outlier kurtosis,
    gradient zeroing, and per-layer SQNR across Part A and Part B recipes.
    """
    bf_a = part_a_recipes["bf16_baseline"]
    naive_a = part_a_recipes["te_nvfp4_naive_prefix_vit"]
    sr2d_a = part_a_recipes["te_nvfp4_sr2d_prefix_vit"]

    # Compare per-layer SQNR and kurtosis at final probe
    sr_probe_final = sr2d_a["tensor_probes"][-1]["layers"]
    bf_probe_final = bf_a["tensor_probes"][-1]["layers"]
    layer_sqnr_summary = {}
    for nm in PART_A_MONITORED_LAYERS:
        layer_sqnr_summary[nm] = {
            "sr2d_weight_sqnr_db": sr_probe_final[nm]["weight_sqnr_db"],
            "sr2d_act_sqnr_db": sr_probe_final[nm]["act_sqnr_db"],
            "sr2d_grad_sqnr_db": sr_probe_final[nm]["grad_sqnr_db"],
            "sr2d_act_kurtosis": sr_probe_final[nm]["act_kurtosis"],
            "sr2d_grad_kurtosis": sr_probe_final[nm]["grad_kurtosis"],
            "sr2d_p_newzero_g16_rtn": sr_probe_final[nm]["p_newzero_g16"],
            "bf16_act_kurtosis": bf_probe_final[nm]["act_kurtosis"],
        }

    diag_a = {
        "late_loss_std_bf16": bf_a["stability_summary"]["late_loss_std"],
        "late_loss_std_naive_prefix_vit": naive_a["stability_summary"]["late_loss_std"],
        "late_loss_std_sr2d_prefix_vit": sr2d_a["stability_summary"]["late_loss_std"],
        "sr2d_final_gaps": sr2d_a["final_gaps_vs_bf16"],
        "naive_prefix_vit_final_gaps": naive_a["final_gaps_vs_bf16"],
        "all_mot_naive_final_gaps": part_a_recipes["te_nvfp4_all_mot_naive_pad32"]["final_gaps_vs_bf16"],
        "layer_probe_final": layer_sqnr_summary,
        "root_cause_hypotheses": [
            "Cosine LR decay (5e-5 -> 5e-6) shrinks true gradient signal while unbiased SR injection variance eta * sigma_q^2 remains non-zero across 32 quantized layers, motivating final-20% BF16 precision cool-down (Lever A).",
            "Early ViT block 0 (visual.blocks.0.qkv) and LM prefix layer 0 QKV (layers.0.p_qkv) exhibit elevated activation/gradient kurtosis and bottleneck downstream flow-matching conditioning, motivating TE-native scope tightening + cool-down (Lever B).",
        ],
    }

    mr_b = part_b_recipes["mixed_rht"]
    diag_b = {
        "bf16_final_eval": part_b_recipes["bf16"]["final_eval"],
        "naive_final_gaps": part_b_recipes["naive"]["final_gaps_vs_bf16"],
        "sr2d_final_gaps": part_b_recipes["sr2d"]["final_gaps_vs_bf16"],
        "mixed_rht_final_gaps": mr_b["final_gaps_vs_bf16"],
        "mixed_rht_late_loss_std": mr_b["stability_summary"]["late_loss_std"],
    }
    return {"part_a": diag_a, "part_b": diag_b}


def _build_r2_refinement_configs(
    *,
    num_steps: int,
    best_a: str,
    best_b: str,
    part_a_recipes: Dict[str, dict],
    part_b_recipes: Dict[str, dict],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build deterministic refinement_levers and refined_recipe_config blocks for R2."""
    anneal_start_step = int(0.8 * num_steps) + 1
    bf16_cooldown_fraction = 0.20
    refinement_levers: Dict[str, Any] = {
        "part_a": {
            "lever_a": {
                "recipe": "te_nvfp4_sr2d_prefix_vit_annealed",
                "mechanism": "Final 20% BF16 precision cool-down to eliminate late-stage SR quantization variance floor",
                "quantized_layers_count": 32,
                "scope": "prefix_vit_32 (lm_prefix + vit_block)",
                "weight_2d": True,
                "grad_sr": True,
                "disable_rht": True,
                "anneal_from_ratio": 0.8,
                "anneal_start_step": anneal_start_step,
                "bf16_cooldown_fraction": bf16_cooldown_fraction,
                "protected_modules": [
                    "action_expert (a_qkv, a_proj, a_mlp)",
                    "embed",
                    "visual.patch_w",
                    "visual.merger",
                    "action_preprocessor",
                ],
                "newly_protected_vs_prefix_vit": [],
            },
            "lever_b": {
                "recipe": "te_nvfp4_mixed_scope_annealed",
                "mechanism": "TE-native scope tightening protecting high-kurtosis early blocks + final 20% BF16 cool-down",
                "quantized_layers_count": 27,
                "scope": "mixed_scope_27 (protect visual.blocks[0], layers[0].p_qkv, action, embed, merger, stem)",
                "weight_2d": True,
                "grad_sr": True,
                "disable_rht": True,
                "anneal_from_ratio": 0.8,
                "anneal_start_step": anneal_start_step,
                "bf16_cooldown_fraction": bf16_cooldown_fraction,
                "protected_modules": [
                    "visual.blocks.0",
                    "layers.0.p_qkv",
                    "action_expert (a_qkv, a_proj, a_mlp)",
                    "embed",
                    "visual.patch_w",
                    "visual.merger",
                    "action_preprocessor",
                ],
                "newly_protected_vs_prefix_vit": ["visual.blocks.0", "layers.0.p_qkv"],
            },
        },
        "part_b": {
            "lever_a": {
                "recipe": "mixed_rht_annealed",
                "mechanism": "Final 20% BF16 precision cool-down after 80% Mixed RHT NVFP4",
                "quantized_layers_count": 16,
                "scope": "all_blocks_16_protect_embed_heads",
                "weight_2d": True,
                "grad_sr": True,
                "rht_wgrad": 16,
                "ms_eden_correction": False,
                "anneal_from_ratio": 0.8,
                "anneal_start_step": anneal_start_step,
                "bf16_cooldown_fraction": bf16_cooldown_fraction,
                "protected_modules": ["tok_emb", "pos_emb", "act_in", "ce_head", "flow_head"],
            },
            "lever_b": {
                "recipe": "mixed_rht_ms_eden_annealed",
                "mechanism": "Unbiased MS-EDEN projection-gain correction (gamma in [0.85, 1.15]) + Wgrad RHT-16 + final 20% BF16 cool-down",
                "quantized_layers_count": 16,
                "scope": "all_blocks_16_protect_embed_heads",
                "weight_2d": True,
                "grad_sr": True,
                "rht_wgrad": 16,
                "ms_eden_correction": True,
                "ms_eden_gamma_clamp": [0.85, 1.15],
                "anneal_from_ratio": 0.8,
                "anneal_start_step": anneal_start_step,
                "bf16_cooldown_fraction": bf16_cooldown_fraction,
                "protected_modules": ["tok_emb", "pos_emb", "act_in", "ce_head", "flow_head"],
            },
        },
    }

    part_a_annealed = best_a in ("te_nvfp4_sr2d_prefix_vit_annealed", "te_nvfp4_mixed_scope_annealed")
    part_b_annealed = best_b in ("mixed_rht_annealed", "mixed_rht_ms_eden_annealed")
    refined_recipe_config: Dict[str, Any] = {
        "part_a": {
            "selected_recipe": best_a,
            "anneal_start_step": anneal_start_step if part_a_annealed else None,
            "bf16_cooldown_fraction": bf16_cooldown_fraction if part_a_annealed else 0.0,
            "meta": part_a_recipes[best_a]["meta"],
            "protected_modules": (
                refinement_levers["part_a"]["lever_b"]["protected_modules"]
                if best_a == "te_nvfp4_mixed_scope_annealed"
                else refinement_levers["part_a"]["lever_a"]["protected_modules"]
            ),
            "candidates": ["te_nvfp4_sr2d_prefix_vit_annealed", "te_nvfp4_mixed_scope_annealed"],
        },
        "part_b": {
            "selected_recipe": best_b,
            "anneal_start_step": anneal_start_step if part_b_annealed else None,
            "bf16_cooldown_fraction": bf16_cooldown_fraction if part_b_annealed else 0.0,
            "ms_eden_correction": best_b == "mixed_rht_ms_eden_annealed",
            "meta": part_b_recipes[best_b]["meta"],
            "protected_modules": refinement_levers["part_b"]["lever_a"]["protected_modules"],
            "candidates": ["mixed_rht_annealed", "mixed_rht_ms_eden_annealed"],
        },
    }
    return refinement_levers, refined_recipe_config


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_exp6(
    *,
    num_steps: int = 1200,
    eval_every: int = 100,
    probe_every: int = 100,
    seed: int = 20261211,
    output_path: str = DEFAULT_OUT_PATH,
    cache_dir: Optional[str] = None,
) -> dict:
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # ---- Part A: WallOssMcore on LIBERO-10 ----
    print(
        f"[exp6] Starting Part A (WallOssMcore LIBERO-10, steps={num_steps}, "
        f"eval_every={eval_every}, probe_every={probe_every})",
        flush=True,
    )
    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    part_a_recipes: Dict[str, dict] = {}
    bf16_cache_by_step = None
    bf16_prefix_logits_by_step = None

    part_a_names = [
        "bf16_baseline",
        "te_nvfp4_all_mot_naive_pad32",
        "te_nvfp4_naive_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit",
    ]
    for rname in part_a_names:
        cpath = os.path.join(cache_dir, f"part_a_{rname}.json") if cache_dir else None
        summary, caches, p_logits = _run_part_a_recipe(
            rname,
            data,
            val_batches,
            num_steps=num_steps,
            eval_every=eval_every,
            probe_every=probe_every,
            accum_steps=4,
            seed=seed,
            bf16_cache_by_step=bf16_cache_by_step,
            bf16_prefix_logits_by_step=bf16_prefix_logits_by_step,
            cache_path=cpath,
        )
        if rname == "bf16_baseline":
            bf16_cache_by_step = caches
            bf16_prefix_logits_by_step = p_logits
        part_a_recipes[rname] = summary
        gc.collect()
        torch.cuda.empty_cache()

    _annotate_part_a_gaps(part_a_recipes)

    # Verify identical data-order checksum across all Part A recipes
    checksums_a = {k: v["data_order_checksum"] for k, v in part_a_recipes.items()}
    assert len(set(checksums_a.values())) == 1, f"Part A data-order mismatch: {checksums_a}"

    # ---- Part B: Controlled Dual-Head CE + Flow Proxy ----
    print(f"[exp6] Starting Part B (DualHeadProxyModel, steps={num_steps})", flush=True)
    device = "cuda"
    g_val = torch.Generator(device=device).manual_seed(seed + 8888)
    val_set_b = [_sample_dual_batch(g_val, 32, device=device, stratified_t=True) for _ in range(8)]

    part_b_recipes: Dict[str, dict] = {}
    bf16_caches_b = None
    for mode in ["bf16", "naive", "sr2d", "mixed_rht"]:
        cpath = os.path.join(cache_dir, f"part_b_{mode}.json") if cache_dir else None
        summary_b, caches_b = _run_part_b_recipe(
            mode,
            val_set_b,
            num_steps=num_steps,
            eval_every=eval_every,
            probe_every=probe_every,
            seed=seed,
            bf16_caches=bf16_caches_b,
            cache_path=cpath,
        )
        if mode == "bf16":
            bf16_caches_b = caches_b
        part_b_recipes[mode] = summary_b
        gc.collect()
        torch.cuda.empty_cache()

    _annotate_part_b_gaps(part_b_recipes)
    checksums_b = {k: v["data_order_checksum"] for k, v in part_b_recipes.items()}
    assert len(set(checksums_b.values())) == 1, f"Part B data-order mismatch: {checksums_b}"

    # ---- R2 Trigger Gate Evaluation & Conditional Diagnostic Refinement ----
    triggers = _evaluate_r2_triggers(part_a_recipes, part_b_recipes)
    diagnostics = _build_first_principles_diagnostics(part_a_recipes, part_b_recipes)
    r2_block: Dict[str, Any] = {
        "triggered": triggers["any_triggered"],
        "trigger_gates": triggers,
        "diagnostics": diagnostics,
        "refinement_runs": {},
    }

    if triggers["part_a_te_nvfp4_sr2d_prefix_vit"]["t1_instability"] or triggers["part_a_te_nvfp4_sr2d_prefix_vit"]["t2_widening_or_persistent_gap"]:
        print("[exp6][R2] Part A trigger fired! Running Lever A (BF16 cool-down) & Lever B (scope tightening + cool-down)...", flush=True)
        for ref_name in ("te_nvfp4_sr2d_prefix_vit_annealed", "te_nvfp4_mixed_scope_annealed"):
            cpath = os.path.join(cache_dir, f"part_a_{ref_name}.json") if cache_dir else None
            sum_ref, _, _ = _run_part_a_recipe(
                ref_name,
                data,
                val_batches,
                num_steps=num_steps,
                eval_every=eval_every,
                probe_every=probe_every,
                accum_steps=4,
                seed=seed,
                bf16_cache_by_step=bf16_cache_by_step,
                bf16_prefix_logits_by_step=bf16_prefix_logits_by_step,
                cache_path=cpath,
            )
            part_a_recipes[ref_name] = sum_ref
            gc.collect()
            torch.cuda.empty_cache()
        _annotate_part_a_gaps(part_a_recipes)
        checksums_a = {k: v["data_order_checksum"] for k, v in part_a_recipes.items()}
        assert len(set(checksums_a.values())) == 1, f"Part A refined data-order mismatch: {checksums_a}"

        # Select best Part A refined recipe by flow_loss & ode_10step_l2_vs_bf16
        cand_a = ("te_nvfp4_sr2d_prefix_vit_annealed", "te_nvfp4_mixed_scope_annealed")
        best_a = min(
            cand_a,
            key=lambda rn: (
                abs(part_a_recipes[rn]["final_gaps_vs_bf16"]["rel_flow_loss_gap"]),
                part_a_recipes[rn]["final_eval"]["ode_10step_l2_vs_bf16"],
            ),
        )
        r2_block["refinement_runs"]["part_a"] = {
            "candidates": list(cand_a),
            "selected_final_methodology": best_a,
            "comparison": {
                rn: {
                    "all_finite": part_a_recipes[rn]["all_finite"],
                    "final_eval": part_a_recipes[rn]["final_eval"],
                    "final_gaps_vs_bf16": part_a_recipes[rn]["final_gaps_vs_bf16"],
                    "stability_summary": part_a_recipes[rn]["stability_summary"],
                }
                for rn in ("te_nvfp4_sr2d_prefix_vit", *cand_a)
            },
        }
    else:
        best_a = "te_nvfp4_sr2d_prefix_vit"

    if triggers["part_b_mixed_rht"]["t1_instability"] or triggers["part_b_mixed_rht"]["t2_widening_or_persistent_gap"]:
        print("[exp6][R2] Part B trigger fired! Running mixed_rht_annealed and mixed_rht_ms_eden_annealed...", flush=True)
        cand_b = ("mixed_rht_annealed", "mixed_rht_ms_eden_annealed")
        for ref_b in cand_b:
            cpath = os.path.join(cache_dir, f"part_b_{ref_b}.json") if cache_dir else None
            sum_b_ref, _ = _run_part_b_recipe(
                ref_b,
                val_set_b,
                num_steps=num_steps,
                eval_every=eval_every,
                probe_every=probe_every,
                seed=seed,
                bf16_caches=bf16_caches_b,
                cache_path=cpath,
            )
            part_b_recipes[ref_b] = sum_b_ref
        _annotate_part_b_gaps(part_b_recipes)
        checksums_b = {k: v["data_order_checksum"] for k, v in part_b_recipes.items()}
        assert len(set(checksums_b.values())) == 1, f"Part B refined data-order mismatch: {checksums_b}"
        best_b = min(
            cand_b,
            key=lambda rn: (
                abs(part_b_recipes[rn]["final_gaps_vs_bf16"]["rel_x_loss_gap"])
                + abs(part_b_recipes[rn]["final_gaps_vs_bf16"]["rel_ce_gap"]),
                part_b_recipes[rn]["final_eval"]["ode_10step_l2_vs_bf16"],
            ),
        )
        r2_block["refinement_runs"]["part_b"] = {
            "candidates": list(cand_b),
            "selected_final_methodology": best_b,
            "comparison": {
                rn: {
                    "all_finite": part_b_recipes[rn]["all_finite"],
                    "final_eval": part_b_recipes[rn]["final_eval"],
                    "final_gaps_vs_bf16": part_b_recipes[rn]["final_gaps_vs_bf16"],
                    "stability_summary": part_b_recipes[rn]["stability_summary"],
                }
                for rn in ("mixed_rht", *cand_b)
            },
        }
    else:
        best_b = "mixed_rht"

    refinement_levers, refined_recipe_config = _build_r2_refinement_configs(
        num_steps=num_steps,
        best_a=best_a,
        best_b=best_b,
        part_a_recipes=part_a_recipes,
        part_b_recipes=part_b_recipes,
    )
    r2_block["refinement_levers"] = refinement_levers
    r2_block["refined_recipe_config"] = refined_recipe_config

    # Free cached BF16 reference logits immediately after Part A & B finish
    del bf16_cache_by_step, bf16_prefix_logits_by_step, bf16_caches_b, val_batches, val_set_b, data
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "num_steps": num_steps,
            "eval_every": eval_every,
            "probe_every": probe_every,
            "elapsed_sec": float(time.time() - t0),
            "final_methodology_part_a": best_a,
            "final_methodology_part_b": best_b,
        },
        "part_a_walloss_libero10": {
            "num_steps": num_steps,
            "batch_size": 4,
            "grad_accum": 4,
            "effective_batch_size": 16,
            "lr": 5e-5,
            "min_lr": 5e-6,
            "warmup_steps": max(1, int(0.1 * num_steps)),
            "monitored_layers": PART_A_MONITORED_LAYERS,
            "data_order_checksums": checksums_a,
            "recipes": part_a_recipes,
        },
        "part_b_dual_head_ce_vs_flow": {
            "num_steps": num_steps,
            "batch_size": 32,
            "lr": 3e-4,
            "min_lr": 3e-5,
            "monitored_layers": PART_B_MONITORED_LAYERS,
            "data_order_checksums": checksums_b,
            "recipes": part_b_recipes,
        },
        "r2_diagnostics_and_refinement": r2_block,
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[exp6] Saved {output_path} in {result['meta']['elapsed_sec']:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--probe-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=str, default=DEFAULT_OUT_PATH)
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()

    run_exp6(
        num_steps=args.steps,
        eval_every=args.eval_every,
        probe_every=args.probe_every,
        seed=args.seed,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
