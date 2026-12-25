"""Sub-10,000-step SM120 HiFloat4 (HiF4) ablation suite on 783.9M WallOssMcore (LIBERO-10, 256px).

Ablations tested (default num_steps=1200, effective_batch_size=16, B=8 x accum=2, seed=20261211):
  - bf16_baseline      : Unquantized BF16 reference (exact same LR & data stream)
  - coarse_all_linear  : Coarse-grained HiF4 across all ViT + MoT + Merger linears, no RHT, no SR (grad_hif4)
  - coarse_prefix_vit  : Coarse-grained MoT prefix + ViT linears, action expert BF16 (aligned with NVFP4 scope)
  - attn_hif4          : coarse_all_linear + Attention Q, K, V / QK^T, PV in HiF4
  - grad_bf16          : coarse_all_linear with BF16 backward (quantize_grad=False) vs grad_hif4
  - rht_wgrad          : coarse_all_linear + block-64 RHT on Wgrad
  - rht_all            : coarse_all_linear + block-64 RHT on Fprop, Dgrad, Wgrad
  - sr_grad            : coarse_all_linear + Philox stochastic rounding on backward gradients
  - sr_all             : coarse_all_linear + Philox stochastic rounding on forward & backward

Execution hygiene:
  - When invoked with `--ablation all`, each ablation runs in an isolated `subprocess.run` process
    so CUDA memory never accumulates across runs on WSL2 / RTX 5090 Laptop 24 GB.
  - Enforces `torch.cuda.set_per_process_memory_fraction(0.76, device=0)`, 256px resolution,
    zero spin-warmup loops, `nvidia-smi` thermal pacing (pause >= 75C), and automatic attention
    activation checkpointing if VRAM approaches the 76% cap (~18.2 GiB).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hif4.hif4_linear import HiF4RecipeConfig, patch_walloss_hif4
from hif4_ops import hif4_dequantize, hif4_quantize

DEFAULT_RESULTS_DIR = os.environ.get("WXLM_HIF4_RESULTS", str(_REPO_ROOT / "results" / "hif4"))
DEFAULT_ABLATION_DIR = os.path.join(DEFAULT_RESULTS_DIR, "ablations")
DEFAULT_BLOG_ABLATIONS_OUT = "/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif4_ablations.json"

ABLATION_ORDER = [
    "bf16_baseline",
    "coarse_all_linear",
    "coarse_prefix_vit",
    "attn_hif4",
    "grad_bf16",
    "rht_wgrad",
    "rht_all",
    "sr_grad",
    "sr_all",
    "delayed_s10",
    "delayed_s4_m125",
    "hif4_all_attn_hif8",
    "hif4_rht_all_attn_hif8",
    "hif4_prefix_vit_hif8_action",
    "hif4_prefix_vit_hif8_action_attn",
]

ABLATION_RECIPES: Dict[str, Optional[HiF4RecipeConfig]] = {
    "bf16_baseline": None,
    "coarse_all_linear": HiF4RecipeConfig.from_name("coarse_all_linear"),
    "grad_hif4": HiF4RecipeConfig.from_name("grad_hif4"),  # alias of coarse_all_linear
    "coarse_prefix_vit": HiF4RecipeConfig.from_name("coarse_prefix_vit"),
    "coarse_all_mot_vit": HiF4RecipeConfig.from_name("all_mot_vit"),
    "attn_hif4": HiF4RecipeConfig.from_name("attn_hif4"),
    "grad_bf16": HiF4RecipeConfig.from_name("grad_bf16"),
    "rht_wgrad": HiF4RecipeConfig.from_name("rht_wgrad"),
    "rht_all": HiF4RecipeConfig.from_name("rht_all"),
    "sr_grad": HiF4RecipeConfig.from_name("sr_grad"),
    "sr_all": HiF4RecipeConfig.from_name("sr_all"),
    "delayed_s10": HiF4RecipeConfig.from_name("delayed_s10"),
    "delayed_s4_m125": HiF4RecipeConfig.from_name("delayed_s4_m125"),
    "hif4_all_attn_hif8": HiF4RecipeConfig.from_name("hif4_all_attn_hif8"),
    "hif4_rht_all_attn_hif8": HiF4RecipeConfig.from_name("hif4_rht_all_attn_hif8"),
    "hif4_prefix_vit_hif8_action": HiF4RecipeConfig.from_name("hif4_prefix_vit_hif8_action"),
    "hif4_prefix_vit_hif8_action_attn": HiF4RecipeConfig.from_name("hif4_prefix_vit_hif8_action_attn"),
}


# ---------------------------------------------------------------------------
# HiF4 Tensor Probes & Activation Capture
# ---------------------------------------------------------------------------
def _rms_norm_cpu_or_gpu(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xn.to(x.dtype) * weight.to(x.dtype)


def capture_hif4_activations(
    model: torch.nn.Module,
    raw_batch: dict,
    tok: Dict[str, int],
    layer_names: List[str],
) -> Dict[str, torch.Tensor]:
    """Capture post-norm input activations X on 1 fixed CRN batch under torch.no_grad()."""
    from wall_mcore.data import pack_batch

    act_buf: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def _hk(mod, inp, _out):
            if name in act_buf or not inp or inp[0] is None:
                return
            x = inp[0].detach()
            if hasattr(mod, "layer_norm_weight") and mod.layer_norm_weight is not None:
                x = _rms_norm_cpu_or_gpu(x, mod.layer_norm_weight, eps=1e-6)
            act_buf[name] = x.reshape(-1, x.shape[-1])[:512].cpu()
        return _hk

    for nm in layer_names:
        mod = model.get_submodule(nm)
        hooks.append(mod.register_forward_hook(make_hook(nm)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        pb = pack_batch(raw_batch, tok, device="cuda")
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


def _hif4_qdq(x: torch.Tensor, round_mode: str = "rtn", seed: int = 2026) -> torch.Tensor:
    pay, meta, cols = hif4_quantize(x, round_mode=round_mode, seed=seed)
    return hif4_dequantize(pay, meta, cols=cols, dtype=torch.float32)


def probe_hif4_triplet(
    *,
    weight: torch.Tensor,
    act: Optional[torch.Tensor],
    grad: Optional[torch.Tensor],
    grad_sr: bool = False,
) -> Dict[str, float]:
    from nvfp4.exp6_long_horizon_training import (
        _grad_zeroing_rate,
        _quant_sqnr_and_rel_err,
        _tensor_tail_stats,
    )

    w_gpu = weight.detach().cuda() if not weight.is_cuda else weight.detach()
    w_tail = _tensor_tail_stats(w_gpu)
    w_q = _hif4_qdq(w_gpu, round_mode="rtn")
    w_sqnr, w_rel = _quant_sqnr_and_rel_err(w_gpu, w_q)
    del w_q, w_gpu

    if act is not None and act.numel() > 0:
        a_gpu = act.detach().cuda() if not act.is_cuda else act.detach()
        a_tail = _tensor_tail_stats(a_gpu)
        a_q = _hif4_qdq(a_gpu, round_mode="rtn")
        a_sqnr, _ = _quant_sqnr_and_rel_err(a_gpu, a_q)
        del a_q, a_gpu
    else:
        a_tail = {"kurtosis": 0.0, "crest": 0.0, "outlier_frac_3std": 0.0}
        a_sqnr = 0.0

    if grad is not None and grad.numel() > 0:
        g_gpu = grad.detach().cuda() if not grad.is_cuda else grad.detach()
        g_tail = _tensor_tail_stats(g_gpu)
        g_q_rtn = _hif4_qdq(g_gpu, round_mode="rtn")
        p_nz_rtn = _grad_zeroing_rate(g_gpu, g_q_rtn)
        del g_q_rtn
        g_q_sr = _hif4_qdq(g_gpu, round_mode="sr", seed=2026)
        p_nz_sr = _grad_zeroing_rate(g_gpu, g_q_sr)
        if grad_sr:
            g_sqnr, _ = _quant_sqnr_and_rel_err(g_gpu, g_q_sr)
            del g_q_sr
        else:
            del g_q_sr
            g_q_eff = _hif4_qdq(g_gpu, round_mode="rtn")
            g_sqnr, _ = _quant_sqnr_and_rel_err(g_gpu, g_q_eff)
            del g_q_eff
        del g_gpu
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
        "p_newzero_hif4": p_nz_rtn,
        "p_newzero_sr_hif4": p_nz_sr,
        "grad_sqnr_db": g_sqnr,
    }


def summarize_hif4_probes(layer_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    vals = list(layer_metrics.values())
    if not vals:
        return {}
    return {
        "mean_weight_sqnr_db": float(np.mean([v["weight_sqnr_db"] for v in vals])),
        "mean_act_sqnr_db": float(np.mean([v["act_sqnr_db"] for v in vals])),
        "mean_grad_sqnr_db": float(np.mean([v["grad_sqnr_db"] for v in vals])),
        "mean_p_newzero_hif4": float(np.mean([v["p_newzero_hif4"] for v in vals])),
        "max_p_newzero_hif4": float(np.max([v["p_newzero_hif4"] for v in vals])),
        "mean_ste_subgrid_drift_rel_fro": float(np.mean([v["weight_rel_fro_err"] for v in vals])),
        "mean_act_kurtosis": float(np.mean([v["act_kurtosis"] for v in vals])),
        "max_act_kurtosis": float(np.max([v["act_kurtosis"] for v in vals])),
        "mean_grad_kurtosis": float(np.mean([v["grad_kurtosis"] for v in vals])),
        "max_grad_kurtosis": float(np.max([v["grad_kurtosis"] for v in vals])),
        "mean_weight_outlier_frac_3std": float(np.mean([v["weight_outlier_frac_3std"] for v in vals])),
        "mean_act_outlier_frac_3std": float(np.mean([v["act_outlier_frac_3std"] for v in vals])),
    }


def _enable_attn_recompute_if_vram_high(model: torch.nn.Module, threshold_gib: float = 16.8) -> bool:
    if not torch.cuda.is_available():
        return False
    alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    if alloc_gib < threshold_gib:
        return False
    changed = False
    for lyr in getattr(model, "layers", []):
        if not getattr(lyr, "checkpoint_attn", False):
            lyr.checkpoint_attn = True
            changed = True
    for blk in getattr(getattr(model, "visual", None), "blocks", []):
        if not getattr(blk, "checkpoint_attn", False):
            blk.checkpoint_attn = True
            changed = True
    if changed:
        print(
            f"[SafetyGuard] Peak VRAM {alloc_gib:.2f} GiB >= {threshold_gib:.2f} GiB; "
            f"enabled selective core_attn recomputation.",
            flush=True,
        )
    return changed


# ---------------------------------------------------------------------------
# Single-Run Ablation Worker
# ---------------------------------------------------------------------------
def run_single_ablation(
    ablation_name: str,
    *,
    num_steps: int = 1200,
    eval_every: int = 300,
    probe_every: int = 300,
    seed: int = 20261211,
    ablation_dir: str = DEFAULT_ABLATION_DIR,
    force: bool = False,
) -> dict:
    if ablation_name not in ABLATION_RECIPES:
        raise ValueError(f"Unknown ablation={ablation_name!r}; expected one of {tuple(ABLATION_RECIPES)}")

    os.makedirs(ablation_dir, exist_ok=True)
    cache_path = os.path.join(ablation_dir, f"{ablation_name}.json")
    bf16_ref_pt = os.path.join(ablation_dir, "bf16_baseline.json.ref.pt")

    if (not force) and os.path.exists(cache_path):
        if ablation_name != "bf16_baseline" or os.path.exists(bf16_ref_pt):
            print(f"[hif4_abl][{ablation_name}] Loaded cached result from {cache_path}", flush=True)
            with open(cache_path) as f:
                return json.load(f)

    from nvfp4.exp6_long_horizon_training import (
        PART_A_MONITORED_LAYERS,
        _eval_prefix_lm_probe,
        _restore_rng_state,
        _save_rng_state,
    )
    from nvfp4.exp7_10k_long_horizon import (
        _GpuSubsetParamShadow,
        _cat_two_raw_b4,
        _compute_stability_10k,
        apply_hardware_safety_interlocks,
        init_single_rank_nccl,
        query_gpu_thermals,
        thermal_pace_guard,
    )
    from nvfp4.walloss_utils import (
        build_walloss_model,
        evaluate_walloss_crn,
        load_walloss_data,
        make_crn_batches,
    )
    from wall_mcore.data import pack_batch
    from wall_mcore.training import (
        LambdaLRSchedule,
        _grad_norm_of,
        get_optimizer,
        make_ddp,
        warmup_cosine_lr_lambda,
        walk_optimizers,
    )
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads

    apply_hardware_safety_interlocks(mem_fraction=0.76)

    bf16_cache_by_step = None
    bf16_prefix_logits_by_step = None
    if ablation_name != "bf16_baseline":
        if os.path.exists(bf16_ref_pt):
            refs = torch.load(bf16_ref_pt, map_location="cpu", weights_only=True)
            bf16_cache_by_step = refs["caches"]
            bf16_prefix_logits_by_step = refs["prefix_logits"]
        else:
            print(
                f"[hif4_abl][{ablation_name}] Warning: {bf16_ref_pt} not found; "
                f"proceeding without BF16 reference comparison.",
                flush=True,
            )

    init_single_rank_nccl(seed=seed)

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, opts, _ = build_walloss_model(data)
    tok = data["tok"]
    recipe_cfg = ABLATION_RECIPES[ablation_name]
    patch_info: Dict[str, Any] = {"recipe": None, "quantized_linears_count": 0, "quantized_attns_count": 0}
    if recipe_cfg is not None:
        patch_info = patch_walloss_hif4(model, recipe_cfg)

    hif4_mods = [m for m in model.modules() if hasattr(m, "is_first_microbatch")]

    ddp = make_ddp(model, opts, grad_reduce_fp32=True)
    base_lr = 5e-5
    opt, _ = get_optimizer(
        ddp,
        optimizer="adam",
        lr=base_lr,
        weight_decay=1e-8,
        betas=(0.9, 0.95),
        eps=1e-8,
        clip_grad=1.0,
        grad_reduce_fp32=True,
    )
    num_warmup = max(1, int(0.1 * num_steps))
    sched = LambdaLRSchedule(
        opt,
        warmup_cosine_lr_lambda(num_warmup=num_warmup, num_training=num_steps, end_ratio=0.1),
    )

    mon_params = [model.get_submodule(nm).weight for nm in PART_A_MONITORED_LAYERS]
    total_elems = sum(p.numel() for p in model.parameters())
    mon_elems = sum(p.numel() for p in mon_params)
    param_shadow = _GpuSubsetParamShadow(mon_params, scale_factor=float(total_elems) / max(1.0, float(mon_elems)))

    epoch = 0
    data["bundle"].set_epoch(epoch)
    train_it = iter(data["bundle"].train_loader)
    for _ in range(len(val_batches)):
        next(train_it)

    def next_raw_b4() -> dict:
        nonlocal epoch, train_it
        try:
            return next(train_it)
        except StopIteration:
            epoch += 1
            data["bundle"].set_epoch(epoch)
            train_it = iter(data["bundle"].train_loader)
            return next(train_it)

    eval_steps_set = {0, num_steps} | {s for s in range(eval_every, num_steps + 1, eval_every)}
    probe_steps_set = {1, num_steps} | {s for s in range(probe_every, num_steps + 1, probe_every)}

    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    out_caches: Dict[int, dict] = {}
    out_prefix_logits: Dict[int, torch.Tensor] = {}
    gpu_thermals: List[Dict[str, float]] = []

    phase_tag = "bf16" if recipe_cfg is None else "hif4"

    def run_eval_at(step_idx: int) -> None:
        if torch.cuda.memory_reserved() > 16.5 * (1024 ** 3):
            torch.cuda.empty_cache()
        rng_st = _save_rng_state()
        try:
            ref_k = bf16_cache_by_step.get(step_idx) if bf16_cache_by_step else None
            mk, ck = evaluate_walloss_crn(
                model,
                val_batches,
                tok,
                pad_prefix=False,
                pad_action=False,
                ref_cache=ref_k,
                ode_batches=4,
            )
            ref_plog = bf16_prefix_logits_by_step.get(step_idx) if bf16_prefix_logits_by_step else None
            pm, pk_cpu = _eval_prefix_lm_probe(
                model,
                val_batches,
                tok,
                pad_prefix=False,
                pad_action=False,
                bf16_ref_logits=ref_plog,
                kl_batches=4,
            )
            if ablation_name == "bf16_baseline":
                out_caches[step_idx] = ck
                if pk_cpu is not None:
                    out_prefix_logits[step_idx] = pk_cpu
            rec_eval = {"step": step_idx, "phase": phase_tag, **mk, **pm}
            eval_history.append(rec_eval)
            print(
                f"[hif4_abl][{ablation_name:20s}] eval step={step_idx:4d}/{num_steps} "
                f"flow={mk['flow_loss']:.5f} mae_gt={mk['ode_10step_mae_vs_gt']:.4f} "
                f"ode_l2={mk['ode_10step_l2_vs_bf16']:.5f} p_ce={pm['prefix_ce_loss']:.4f}",
                flush=True,
            )
        finally:
            _restore_rng_state(rng_st)

    run_eval_at(0)

    data_hasher = hashlib.sha256()
    clean_step_times: List[float] = []
    accum_steps = 2
    grad_sr = (recipe_cfg is not None) and (recipe_cfg.sr_mode in ("grad", "all"))
    recompute_triggered = False

    for step in range(1, num_steps + 1):
        cur_lr = float(sched.get_last_lr()[0])

        raw4 = [next_raw_b4() for _ in range(4)]
        step_real_tokens = 0
        step_ids_sum = 0
        step_act_sum = 0.0
        for rb in raw4:
            am = rb["attention_mask"].bool()
            step_real_tokens += int(am.sum().item())
            step_ids_sum += int(rb["input_ids"][am].sum().item())
            step_act_sum += float(rb["action_chunk"].double().sum().item())
        data_hasher.update(f"{step}:{step_ids_sum}:{step_act_sum:.6f};".encode())

        mbs_b8 = [_cat_two_raw_b4(raw4[0], raw4[1]), _cat_two_raw_b4(raw4[2], raw4[3])]
        packed_mbs = [pack_batch(mb, tok, device="cuda") for mb in mbs_b8]
        del raw4, mbs_b8

        is_probe = step in probe_steps_set
        gw_snapshot: Dict[str, torch.Tensor] = {}

        t_step0 = time.perf_counter()
        ddp.zero_grad_buffer()
        opt.zero_grad()
        step_loss_gpu = torch.zeros((), device="cuda", dtype=torch.float32)

        for m_idx, pb in enumerate(packed_mbs):
            flag = (m_idx == 0)
            for hm in hif4_mods:
                hm.is_first_microbatch = flag
            mb_seed = seed + 50000 + step * 16 + m_idx
            torch.manual_seed(mb_seed)
            torch.cuda.manual_seed_all(mb_seed)
            with (contextlib.nullcontext() if m_idx == accum_steps - 1 else ddp.no_sync()):
                out = ddp(pb)
                loss = out["loss"] / float(accum_steps)
                loss.backward()
            step_loss_gpu = step_loss_gpu + out["flow_loss"].detach().float() / float(accum_steps)
            del out, loss
        del packed_mbs

        finalize_model_grads([ddp])

        if is_probe:
            for nm in PART_A_MONITORED_LAYERS:
                w = model.get_submodule(nm).weight
                mg = getattr(w, "main_grad", None)
                if mg is None:
                    mg = w.grad
                if mg is not None:
                    gw_snapshot[nm] = mg.detach().clone()

        opt_ret = opt.step()
        grad_norm = _grad_norm_of(opt_ret)
        sched.step()

        upd_norm_t, upd_ratio_t = param_shadow.step_norm_and_update_tensors()
        scalars = torch.stack([step_loss_gpu, upd_norm_t.float(), upd_ratio_t.float()]).cpu().tolist()
        step_time_sec = max(1e-6, time.perf_counter() - t_step0)
        step_loss_val, upd_norm, upd_ratio = scalars

        if step <= 5 and (not recompute_triggered):
            recompute_triggered = _enable_attn_recompute_if_vram_high(model, threshold_gib=16.8)

        if step > 10 and not is_probe:
            clean_step_times.append(step_time_sec)

        finite_ok = bool(
            math.isfinite(step_loss_val) and math.isfinite(grad_norm) and math.isfinite(upd_norm)
        )
        per_step.append(
            {
                "step": step,
                "lr": round(cur_lr, 8),
                "phase": phase_tag,
                "train_total_loss": round(float(step_loss_val), 6),
                "train_flow_loss": round(float(step_loss_val), 6),
                "grad_norm": round(float(grad_norm), 6),
                "was_clipped": bool(grad_norm > 1.0) if math.isfinite(grad_norm) else False,
                "param_update_norm": round(float(upd_norm), 7),
                "update_to_weight_ratio": round(float(upd_ratio), 7),
                "step_time_sec": round(float(step_time_sec), 6),
                "samples_per_sec": round(float(16.0 / step_time_sec), 4),
                "tokens_per_sec": round(float(step_real_tokens / step_time_sec), 3),
                "finite_ok": finite_ok,
            }
        )

        if is_probe:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            rng_st = _save_rng_state()
            try:
                act_map = capture_hif4_activations(model, val_batches[0], tok, PART_A_MONITORED_LAYERS)
                layer_probe_dict = {}
                for nm in PART_A_MONITORED_LAYERS:
                    w = model.get_submodule(nm).weight
                    layer_probe_dict[nm] = probe_hif4_triplet(
                        weight=w,
                        act=act_map.pop(nm, None),
                        grad=gw_snapshot.pop(nm, None),
                        grad_sr=grad_sr,
                    )
                tensor_probes.append(
                    {
                        "step": step,
                        "phase": phase_tag,
                        "summary": summarize_hif4_probes(layer_probe_dict),
                        "layers": layer_probe_dict,
                    }
                )
                del act_map, gw_snapshot
            finally:
                _restore_rng_state(rng_st)

        if step in eval_steps_set:
            run_eval_at(step)

        thermal_pace_guard(step, gpu_thermals, breather_sec=0.003, check_every=100, max_temp_c=75.0)

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    mean_step = float(np.mean(clean_step_times)) if clean_step_times else float(np.mean([r["step_time_sec"] for r in per_step]))
    med_step = float(np.median(clean_step_times)) if clean_step_times else mean_step
    stab = _compute_stability_10k(per_step, eval_history, is_part_a=True, anneal_step=None)

    summary = {
        "ablation": ablation_name,
        "recipe": patch_info,
        "num_steps": num_steps,
        "seed": seed,
        "data_order_checksum": data_hasher.hexdigest(),
        "all_finite": stab["all_finite"],
        "peak_vram_mib": peak_vram_mib,
        "recompute_triggered": recompute_triggered,
        "mean_step_sec": mean_step,
        "median_step_sec": med_step,
        "mean_samples_per_sec": float(16.0 / mean_step),
        "mean_tokens_per_sec": float(np.mean([r["tokens_per_sec"] for r in (per_step[10:] if len(per_step) > 10 else per_step)])),
        "clip_fraction": stab["clip_fraction"],
        "max_grad_norm": stab["max_grad_norm"],
        "stability_summary": stab,
        "gpu_thermals": gpu_thermals,
        "final_eval": eval_history[-1],
        "eval_history": eval_history,
        "tensor_probes": tensor_probes,
        "per_step": per_step,
    }
    with open(cache_path, "w") as f:
        json.dump(summary, f, separators=(",", ":"))
    if ablation_name == "bf16_baseline":
        torch.save({"caches": out_caches, "prefix_logits": out_prefix_logits}, bf16_ref_pt)

    del ddp, opt, model, param_shadow, data, val_batches
    gc.collect()
    torch.cuda.empty_cache()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return summary


# ---------------------------------------------------------------------------
# Gap Annotation & Suite Aggregation
# ---------------------------------------------------------------------------
def annotate_ablation_gaps(runs: Dict[str, dict]) -> None:
    if "bf16_baseline" not in runs:
        return
    bf_by_step = {e["step"]: e for e in runs["bf16_baseline"]["eval_history"]}
    bf_final = runs["bf16_baseline"]["final_eval"]
    bf_med = runs["bf16_baseline"]["median_step_sec"]

    for rname, rec in runs.items():
        for ev in rec["eval_history"]:
            ref = bf_by_step.get(ev["step"], bf_final)
            ev["rel_flow_loss_gap"] = (ev["flow_loss"] - ref["flow_loss"]) / max(ref["flow_loss"], 1e-12)
            ev["rel_v_mse_high_t_gap"] = (
                ev["v_mse_by_t_bucket"]["t_075_100"] - ref["v_mse_by_t_bucket"]["t_075_100"]
            ) / max(ref["v_mse_by_t_bucket"]["t_075_100"], 1e-12)
            ev["rel_prefix_ce_gap"] = (ev["prefix_ce_loss"] - ref["prefix_ce_loss"]) / max(ref["prefix_ce_loss"], 1e-12)
        fe = rec["final_eval"]
        fref = bf_by_step.get(fe["step"], bf_final)
        rec["final_gaps_vs_bf16"] = {
            "delta_flow_loss": fe["flow_loss"] - fref["flow_loss"],
            "rel_flow_loss_gap": (fe["flow_loss"] - fref["flow_loss"]) / max(fref["flow_loss"], 1e-12),
            "delta_v_mse_overall": fe["v_mse_overall"] - fref["v_mse_overall"],
            "rel_v_mse_overall_gap": (fe["v_mse_overall"] - fref["v_mse_overall"]) / max(fref["v_mse_overall"], 1e-12),
            "delta_v_mse_high_t": fe["v_mse_by_t_bucket"]["t_075_100"] - fref["v_mse_by_t_bucket"]["t_075_100"],
            "rel_v_mse_high_t_gap": (
                fe["v_mse_by_t_bucket"]["t_075_100"] - fref["v_mse_by_t_bucket"]["t_075_100"]
            ) / max(fref["v_mse_by_t_bucket"]["t_075_100"], 1e-12),
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
            "ode_10step_rel_l2_vs_bf16": fe["ode_10step_rel_l2_vs_bf16"],
            "ode_10step_mae_vs_gt_delta": fe["ode_10step_mae_vs_gt"] - fref["ode_10step_mae_vs_gt"],
            "delta_prefix_ce_loss": fe["prefix_ce_loss"] - fref["prefix_ce_loss"],
            "rel_prefix_ce_gap": (fe["prefix_ce_loss"] - fref["prefix_ce_loss"]) / max(fref["prefix_ce_loss"], 1e-12),
            "prefix_kl_vs_bf16": fe["prefix_kl_vs_bf16"],
            "speedup_vs_bf16": float(bf_med / max(rec["median_step_sec"], 1e-9)),
        }


def finalize_ablation_suite(
    ablation_names: List[str],
    *,
    num_steps: int,
    seed: int,
    ablation_dir: str = DEFAULT_ABLATION_DIR,
    out_paths: Optional[List[str]] = None,
) -> dict:
    runs: Dict[str, dict] = {}
    for nm in ablation_names:
        p = os.path.join(ablation_dir, f"{nm}.json")
        if os.path.exists(p):
            with open(p) as f:
                runs[nm] = json.load(f)
    annotate_ablation_gaps(runs)
    chks = {k: v["data_order_checksum"] for k, v in runs.items()}
    if len(set(chks.values())) > 1:
        raise AssertionError(f"Ablation data_order_checksum mismatch: {chks}")

    compact_table = {}
    for nm, r in runs.items():
        compact_table[nm] = {
            "all_finite": r["all_finite"],
            "peak_vram_mib": r["peak_vram_mib"],
            "mean_step_sec": r["mean_step_sec"],
            "median_step_sec": r["median_step_sec"],
            "mean_samples_per_sec": r["mean_samples_per_sec"],
            "mean_tokens_per_sec": r["mean_tokens_per_sec"],
            "final_eval": r["final_eval"],
            "final_gaps_vs_bf16": r.get("final_gaps_vs_bf16"),
            "stability_summary": r["stability_summary"],
        }

    payload = {
        "meta": {
            "experiment": "exp_hif4_ablations",
            "model": "WallOssMcore",
            "dataset": "LIBERO-10",
            "resolution": 256,
            "num_steps": num_steps,
            "effective_batch_size": 16,
            "micro_batch_x_accum": "8x2",
            "seed": seed,
            "data_order_checksums": chks,
        },
        "summary_table": compact_table,
        "ablations": runs,
    }

    targets = out_paths or [
        os.path.join(DEFAULT_RESULTS_DIR, "hif4_ablations.json"),
        DEFAULT_BLOG_ABLATIONS_OUT,
    ]
    for path in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        print(f"[hif4_abl] Wrote combined ablation results -> {path}", flush=True)
    return payload


def run_ablation_suite_isolated(
    ablation_names: List[str],
    *,
    num_steps: int = 1200,
    eval_every: int = 300,
    probe_every: int = 300,
    seed: int = 20261211,
    ablation_dir: str = DEFAULT_ABLATION_DIR,
    force: bool = False,
) -> dict:
    """Launch each ablation in an isolated single-run subprocess so VRAM never accumulates."""
    script_path = os.path.abspath(__file__)
    for nm in ablation_names:
        cache_path = os.path.join(ablation_dir, f"{nm}.json")
        bf16_ref = os.path.join(ablation_dir, "bf16_baseline.json.ref.pt")
        if (not force) and os.path.exists(cache_path) and (nm != "bf16_baseline" or os.path.exists(bf16_ref)):
            print(f"[hif4_abl][parent] Skipping completed {nm} ({cache_path})", flush=True)
            continue
        cmd = [
            sys.executable,
            script_path,
            "--ablation", nm,
            "--steps", str(num_steps),
            "--eval-every", str(eval_every),
            "--probe-every", str(probe_every),
            "--seed", str(seed),
            "--ablation-dir", ablation_dir,
        ]
        if force:
            cmd.append("--force")
        print(f"[hif4_abl][parent] Launching isolated subprocess for {nm}...", flush=True)
        subprocess.run(cmd, check=True)
        time.sleep(3.0)  # allow WSL2 CUDA driver context teardown between subprocesses

    return finalize_ablation_suite(
        ablation_names,
        num_steps=num_steps,
        seed=seed,
        ablation_dir=ablation_dir,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="SM120 HiFloat4 sub-10k ablation suite on WallOssMcore")
    ap.add_argument(
        "--ablation",
        default="all",
        choices=["all", "finalize"] + list(ABLATION_RECIPES.keys()),
        help="Single ablation name, 'all' (isolated subprocess per run), or 'finalize'.",
    )
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--probe-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--ablation-dir", type=str, default=DEFAULT_ABLATION_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.ablation == "all":
        run_ablation_suite_isolated(
            ABLATION_ORDER,
            num_steps=args.steps,
            eval_every=args.eval_every,
            probe_every=args.probe_every,
            seed=args.seed,
            ablation_dir=args.ablation_dir,
            force=args.force,
        )
    elif args.ablation == "finalize":
        finalize_ablation_suite(
            ABLATION_ORDER,
            num_steps=args.steps,
            seed=args.seed,
            ablation_dir=args.ablation_dir,
        )
    else:
        run_single_ablation(
            args.ablation,
            num_steps=args.steps,
            eval_every=args.eval_every,
            probe_every=args.probe_every,
            seed=args.seed,
            ablation_dir=args.ablation_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main()
