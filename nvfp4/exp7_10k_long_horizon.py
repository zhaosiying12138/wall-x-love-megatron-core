"""Experiment 7: 10,000-Step Ultra-Long-Horizon NVFP4 VLA Training Extrapolation,
Phase-Transition Shock Telemetry, and Round-3 (R3) Theoretical Iteration.

Validates whether 1,200-step NVFP4 training conclusions extrapolate to 10,000 optimizer steps
(8.33x longer horizon: 160,000 robot trajectories on 783.9M WallOssMcore LIBERO-10 in Part A;
320,000 infinite-stream samples on DualHeadProxyModel CE + Flow-Matching in Part B), diagnoses
10k-horizon pathologies (STE threshold limit-cycle floor, sub-grid weight drift ||W - Q(W)||_F,
hard-switch basin-mismatch shock at step 8,001, and cosine-tail LR starvation), and verifies
Round-3 (R3) theoretical refinements when 10k trigger gates fire.

Hardware Safety Interlocks (Laptop RTX 5090 WSL2 Protection):
  1. Hard CUDA allocator cap at 76% of physical VRAM (~18.6 GiB) so WDDM never swaps/resets.
  2. Pure 256px Eager execution + explicit TE `is_first_microbatch` 2D weight caching (no multi-GB
     CUDA Graph pool bloat, no artificial spin-warmup power spikes).
  3. Inter-step micro-pacing + live GPU thermal watchdog (auto cool-down pause if temp >= 75 C).
  4. Per-500-step incremental checkpointing and per-recipe isolated execution.
"""
from __future__ import annotations

from pathlib import Path
import sys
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
import socket
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nvfp4.nvfp4_quant as nq
from nvfp4.exp2_loss_gap_recipes import (
    DualHeadProxyModel,
    _ToggleAutocastCtx,
    _sample_dual_batch,
)
from nvfp4.exp6_long_horizon_training import (
    PART_A_MONITORED_LAYERS,
    PART_B_MONITORED_LAYERS,
    _capture_part_a_activations,
    _eval_prefix_lm_probe,
    _layer_uses_2d_and_sr,
    _patch_dual_head_ms_eden,
    _probe_tensor_triplet,
    _restore_rng_state,
    _save_rng_state,
    _set_dual_head_quant_enabled,
    _summarize_probe_layers,
)
from nvfp4.nvfp4_quant import (
    E2M1_MAX,
    FP8_E4M3_MAX,
    NVFP4_BLOCK_SIZE,
    NVFP4SimulatedLinear,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
    quantize_e2m1_rtn,
    quantize_e2m1_sr,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    evaluate_walloss_crn,
    load_walloss_data,
    make_crn_batches,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
DEFAULT_CACHE_DIR = os.path.join(RESULTS_DIR, "exp7_cache")
DEFAULT_OUT_PATH = os.path.join(RESULTS_DIR, "exp7_10k_long_horizon.json")


# ---------------------------------------------------------------------------
# Hardware Safety Interlocks (WSL2 Laptop RTX 5090 Protection)
# ---------------------------------------------------------------------------
def apply_hardware_safety_interlocks(mem_fraction: float = 0.76) -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(mem_fraction, device=0)
        except Exception:
            pass


def query_gpu_thermals() -> Dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "temp_c": float(parts[0]),
            "power_w": float(parts[1]),
            "mem_mib": float(parts[2]),
        }
    except Exception:
        return {"temp_c": 0.0, "power_w": 0.0, "mem_mib": 0.0}


def thermal_pace_guard(
    step: int,
    telemetry_log: List[Dict[str, float]],
    *,
    breather_sec: float = 0.003,
    check_every: int = 100,
    max_temp_c: float = 75.0,
) -> None:
    if breather_sec > 0.0:
        time.sleep(breather_sec)
    if step % check_every == 0:
        info = query_gpu_thermals()
        info["step"] = int(step)
        telemetry_log.append(info)
        while info["temp_c"] >= max_temp_c:
            print(
                f"[SafetyGuard] GPU temp {info['temp_c']:.0f}C >= {max_temp_c:.0f}C at step {step}; "
                f"pausing 4.0s to cool down...",
                flush=True,
            )
            time.sleep(4.0)
            info = query_gpu_thermals()


def init_single_rank_nccl(seed: int = 20261211) -> None:
    if torch.distributed.is_initialized():
        return
    from wall_mcore.initialize import initialize_distributed

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    initialize_distributed(seed, 1, shared_gpu=False, cudagraph_rng=False, backend="nccl")


# ---------------------------------------------------------------------------
# Sync-Free Bit-Exact GPU Fast-Path for Simulated NVFP4 (Part B Only)
# ---------------------------------------------------------------------------
def _nvfp4_quantize_1d_nosync(
    x: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    stochastic_rounding: bool = False,
    generator: Optional[torch.Generator] = None,
    return_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
    if return_stats:
        return nvfp4_quantize_1d(
            x,
            block_size=block_size,
            stochastic_rounding=stochastic_rounding,
            generator=generator,
            return_stats=True,
        )
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).float()
    rows, cols = x2d.shape
    pad_c = (-cols) % block_size
    if pad_c:
        x2d = F.pad(x2d, (0, pad_c))
    cols_pad = x2d.shape[1]

    amax = x2d.abs().max()
    safe_amax = torch.where(amax > 0.0, amax, torch.ones_like(amax))
    global_encode_scale = torch.where(
        amax > 0.0, (E2M1_MAX * FP8_E4M3_MAX) / safe_amax, torch.zeros_like(amax)
    )
    global_decode_scale = amax / (E2M1_MAX * FP8_E4M3_MAX)

    xb = x2d.view(rows, cols_pad // block_size, block_size)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    b_dec_raw = ((b_amax / E2M1_MAX) * global_encode_scale).clamp(max=FP8_E4M3_MAX)
    b_dec_fp8 = b_dec_raw.to(torch.float8_e4m3fn).float()
    eff_dec = b_dec_fp8 * global_decode_scale
    eff_enc = torch.where(eff_dec > 0.0, 1.0 / eff_dec, torch.zeros_like(eff_dec))

    x_scaled = xb * eff_enc
    q = quantize_e2m1_sr(x_scaled, generator=generator) if stochastic_rounding else quantize_e2m1_rtn(x_scaled)
    return (q * eff_dec).view(rows, cols_pad)[:, :cols].reshape(orig_shape).to(orig_dtype)


def _nvfp4_quantize_2d_nosync(
    w: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    stochastic_rounding: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    orig_dtype = w.dtype
    m, k = w.shape
    pad_m = (-m) % block_size
    pad_k = (-k) % block_size
    wf = F.pad(w.float(), (0, pad_k, 0, pad_m)) if (pad_m or pad_k) else w.float()
    mp, kp = wf.shape

    amax = wf.abs().max()
    safe_amax = torch.where(amax > 0.0, amax, torch.ones_like(amax))
    global_encode_scale = torch.where(
        amax > 0.0, (E2M1_MAX * FP8_E4M3_MAX) / safe_amax, torch.zeros_like(amax)
    )
    global_decode_scale = amax / (E2M1_MAX * FP8_E4M3_MAX)

    wb = wf.view(mp // block_size, block_size, kp // block_size, block_size)
    b_amax = wb.abs().amax(dim=(1, 3), keepdim=True)
    b_dec_raw = ((b_amax / E2M1_MAX) * global_encode_scale).clamp(max=FP8_E4M3_MAX)
    b_dec_fp8 = b_dec_raw.to(torch.float8_e4m3fn).float()
    eff_dec = b_dec_fp8 * global_decode_scale
    eff_enc = torch.where(eff_dec > 0.0, 1.0 / eff_dec, torch.zeros_like(eff_dec))

    w_scaled = wb * eff_enc
    q = quantize_e2m1_sr(w_scaled, generator=generator) if stochastic_rounding else quantize_e2m1_rtn(w_scaled)
    return (q * eff_dec).view(mp, kp)[:m, :k].to(orig_dtype)


@contextlib.contextmanager
def sync_free_nvfp4_sim():
    # Verify bit-for-bit equality before patching
    t_test = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    assert torch.equal(nvfp4_quantize_1d(t_test), _nvfp4_quantize_1d_nosync(t_test))
    assert torch.equal(nvfp4_quantize_2d(t_test), _nvfp4_quantize_2d_nosync(t_test))
    del t_test
    orig_1d, orig_2d = nq.nvfp4_quantize_1d, nq.nvfp4_quantize_2d
    nq.nvfp4_quantize_1d = _nvfp4_quantize_1d_nosync
    nq.nvfp4_quantize_2d = _nvfp4_quantize_2d_nosync
    try:
        yield
    finally:
        nq.nvfp4_quantize_1d = orig_1d
        nq.nvfp4_quantize_2d = orig_2d


# ---------------------------------------------------------------------------
# Lightweight GPU Parameter-Update Tracker (Zero 3.14 GB/step PCIe Thrashing)
# ---------------------------------------------------------------------------
class _GpuSubsetParamShadow:
    """Tracks exact FP32 ||Delta theta||_2 / ||theta||_2 on monitored GPU parameters every step
    with < 80 MiB GPU footprint and ZERO host-to-GPU PCIe streaming.
    """

    def __init__(self, params: List[torch.Tensor], scale_factor: float = 1.0):
        self.params = [p for p in params if p.numel() > 0]
        self.shadows = [p.detach().float().clone() for p in self.params]
        self.scale_factor = float(scale_factor)

    def step_norm_and_update_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        diff_sq = torch.zeros((), device="cuda", dtype=torch.float64)
        prev_sq = torch.zeros((), device="cuda", dtype=torch.float64)
        with torch.no_grad():
            for p, sh in zip(self.params, self.shadows):
                pf = p.detach().float()
                d = pf - sh
                diff_sq = diff_sq + d.double().pow(2).sum()
                prev_sq = prev_sq + sh.double().pow(2).sum()
                sh.copy_(pf)
        upd_norm = diff_sq.sqrt() * math.sqrt(self.scale_factor)
        prev_norm = (prev_sq.sqrt() * math.sqrt(self.scale_factor)).clamp(min=1e-12)
        return upd_norm, upd_norm / prev_norm


def _build_eval_schedule(num_steps: int, eval_every: int, anneal_step: Optional[int]) -> List[int]:
    pts = {0, 300, 1200, num_steps}
    for s in range(eval_every, num_steps + 1, eval_every):
        pts.add(s)
    if anneal_step is not None and 1 <= anneal_step < num_steps:
        for delta in (0, 1, 50, 200):
            if 0 <= anneal_step + delta <= num_steps:
                pts.add(anneal_step + delta)
    # Ensure bf16 reference evaluates at ALL transition points (e.g. 0.80 * num_steps and 0.75 * num_steps)
    for ratio in (0.75, 0.80):
        sw = int(ratio * num_steps)
        for delta in (0, 1, 50, 200):
            if 0 <= sw + delta <= num_steps:
                pts.add(sw + delta)
    return sorted(p for p in pts if 0 <= p <= num_steps)


def _compute_stability_10k(
    per_step: List[dict],
    eval_history: List[dict],
    *,
    is_part_a: bool,
    anneal_step: Optional[int],
) -> dict:
    n = len(per_step)
    all_fin = all(r["finite_ok"] for r in per_step)
    gnorms = np.array([r["grad_norm"] for r in per_step], dtype=np.float64)
    losses = np.array([r["train_total_loss"] for r in per_step], dtype=np.float64)
    clips = np.array([1.0 if r["was_clipped"] else 0.0 for r in per_step], dtype=np.float64)

    late_start = int(0.70 * n)
    late_losses = losses[late_start:]
    late_clips = clips[late_start:]

    # Rolling-50 median spike ratio over final 30% of training
    spike_ratios = []
    for idx in range(max(50, late_start), n):
        med50 = float(np.median(losses[idx - 50 : idx]))
        if med50 > 1e-12:
            spike_ratios.append(float(losses[idx] / med50))
    max_spike = float(max(spike_ratios)) if spike_ratios else 1.0
    spike_gt_2x = int(sum(1 for r in spike_ratios if r > 2.0))

    # Measure exact precision-handoff shock around anneal_step (step sw -> sw+1)
    switch_loss_jump = 0.0
    switch_grad_jump_ratio = 1.0
    ev_by_step = {e["step"]: e for e in eval_history}
    if anneal_step is not None and anneal_step in ev_by_step and (anneal_step + 1) in ev_by_step:
        key = "flow_loss" if is_part_a else "total_loss"
        switch_loss_jump = float(ev_by_step[anneal_step + 1][key] - ev_by_step[anneal_step][key])
    if anneal_step is not None and 10 < anneal_step < n:
        pre_gn = float(np.median(gnorms[max(0, anneal_step - 20) : anneal_step]))
        post_gn = float(gnorms[anneal_step])  # 0-indexed index anneal_step == step anneal_step+1
        switch_grad_jump_ratio = float(post_gn / max(pre_gn, 1e-12))

    xs = np.arange(len(late_losses), dtype=np.float64)
    slope = float(np.polyfit(xs, late_losses, 1)[0]) if len(late_losses) >= 2 else 0.0

    out = {
        "all_finite": bool(all_fin),
        "clip_fraction": float(clips.mean()),
        "late_clip_fraction": float(late_clips.mean()),
        "max_grad_norm": float(gnorms.max()),
        "mean_grad_norm": float(gnorms.mean()),
        "late_max_spike_ratio_vs_roll50med": max_spike,
        "late_spike_count_gt_2x": spike_gt_2x,
        "late_loss_mean": float(late_losses.mean()),
        "late_loss_std": float(late_losses.std()),
        "late_loss_slope_per_step": slope,
        "switch_eval_loss_jump": switch_loss_jump,
        "switch_grad_norm_jump_ratio": switch_grad_jump_ratio,
    }
    if is_part_a:
        early_ode = next((e["ode_10step_l2_vs_bf16"] for e in eval_history if e["step"] >= 1000), 0.0)
        final_ode = eval_history[-1]["ode_10step_l2_vs_bf16"]
        out["ode_l2_ratio_final_vs_1k"] = (
            1.0 if early_ode <= 1e-12 else float(final_ode / early_ode)
        )
    return out


# ---------------------------------------------------------------------------
# PART B: 10,000-Step Controlled Dual-Head (CE + Flow-Matching) Infinite Stream
# ---------------------------------------------------------------------------
def _snap_dual_head_weights_to_nvfp4_grid(model: nn.Module) -> float:
    """R3 Zero-Shock Grid Snap: at the precision-switch boundary t_sw, anchor continuous
    master weights W <- Q_2D(W) so the BF16 cool-down starts at the EXACT evaluated point
    hat{W}_{t_sw} rather than jumping across 8% un-evaluated sub-grid STE dark matter!
    Returns mean relative Frobenius snap distance ||W - Q_2D(W)||_F / ||W||_F.
    """
    rels = []
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, NVFP4SimulatedLinear) and m.cfg.quant_fprop:
                w = m.weight.data
                wq = nvfp4_quantize_2d(w) if m.cfg.weight_2d else nvfp4_quantize_1d(w, stochastic_rounding=False)
                rel = float((w.float() - wq.float()).norm().item() / max(w.float().norm().item(), 1e-12))
                rels.append(rel)
                w.copy_(wq)
    return float(np.mean(rels)) if rels else 0.0


def run_part_b_10k_recipe(
    mode: str,
    val_set: List[tuple],
    *,
    num_steps: int = 10000,
    eval_every: int = 500,
    probe_every: int = 500,
    seed: int = 20261211,
    bf16_caches: Optional[Dict[int, dict]] = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> Tuple[dict, Optional[Dict[int, dict]]]:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"part_b_10k_{mode}.json")
    ref_pt = cache_path + ".ref.pt"
    if os.path.exists(cache_path):
        if mode != "bf16":
            print(f"[exp7B][{mode}] Loaded cached 10k result from {cache_path}", flush=True)
            with open(cache_path) as f:
                return json.load(f), None
        elif os.path.exists(ref_pt):
            print(f"[exp7B][{mode}] Loaded cached 10k BF16 result + refs from {cache_path}", flush=True)
            with open(cache_path) as f:
                s = json.load(f)
            refs = torch.load(ref_pt, map_location="cpu", weights_only=True)
            return s, refs["caches"]

    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Supported modes:
    # - bf16, naive, sr2d, mixed_rht (pure 10,000 steps)
    # - mixed_rht_annealed (R2 extrapolated: hard switch to BF16 at 0.80 * T = 8,000, cosine tail)
    # - mixed_rht_r3_grid_snap_tail (R3 Theory Iteration: Zero-Shock Grid Snap W <- Q_2D(W) at 0.80 * T
    #   + AdamW second-moment variance recalibration + Warm-Tail Cosine Micro-Anneal & Tail EMA!)
    is_r2_anneal = (mode == "mixed_rht_annealed")
    is_r3_snap = (mode == "mixed_rht_r3_grid_snap_tail")
    is_r3_opp = (mode == "mixed_rht_r3_opp_bridge")
    is_r3_sgdr = (mode == "mixed_rht_r3_sgdr")
    is_r3 = (is_r3_snap or is_r3_opp or is_r3_sgdr)
    base_mode = "mixed_rht" if (is_r2_anneal or is_r3) else mode
    anneal_step = int(0.80 * num_steps) if (is_r2_anneal or is_r3) else None

    model = DualHeadProxyModel(quant_mode=base_mode).to(device)
    ms_eden_state = {"enabled": is_r3}
    if is_r3:
        _patch_dual_head_ms_eden(model, ms_eden_state)

    base_lr = 3e-4
    min_lr = 3e-5
    if is_r3_sgdr:
        flow_params, backbone_params = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in pname for k in ("flow", "v_head", "act", "t_mlp", "time")):
                flow_params.append(p)
            else:
                backbone_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": base_lr, "group_role": "backbone"},
                {"params": flow_params, "lr": base_lr, "group_role": "flow_head"},
            ],
            lr=base_lr,
            betas=(0.9, 0.95),
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=1e-4)

    def lr_for_step(step_1idx: int, role: str = "backbone") -> float:
        if is_r3_sgdr and anneal_step is not None and step_1idx > anneal_step:
            # R3-SGDR (Sub-Grid Snap + Decoupled Wiener Un-Attenuation Relaxation Bridge):
            # - Quantized backbone: gentle bridge (0.38 -> 0.02 * base_lr) after Zero-Shock Grid Snap
            #   so discrete CE modes stay locked below BF16;
            # - Continuous Flow Head: stronger un-attenuation bridge (1.25 -> 0.02 * base_lr) to rapidly
            #   reverse errors-in-variables Wiener shrinkage W_flow = Cov(v,h)(Sigma_h + Sigma_eta)^{-1}
            #   on low-eigenvalue high-t terminal velocity modes!
            tail_total = max(1, num_steps - anneal_step)
            ramp_steps = max(1, min(80, tail_total // 12))
            dt_step = step_1idx - anneal_step
            lr_peak_bridge = (1.25 if role == "flow_head" else 0.38) * base_lr
            lr_end_bridge = 0.02 * base_lr
            if dt_step <= ramp_steps:
                lr_start = 0.08 * base_lr
                return lr_start + (lr_peak_bridge - lr_start) * (dt_step / float(ramp_steps))
            prog_tail = (dt_step - ramp_steps) / float(max(1, tail_total - ramp_steps))
            return lr_end_bridge + 0.5 * (lr_peak_bridge - lr_end_bridge) * (1.0 + math.cos(math.pi * prog_tail))
        if is_r3_opp and anneal_step is not None and step_1idx > anneal_step:
            tail_total = max(1, num_steps - anneal_step)
            ramp_steps = max(1, min(100, tail_total // 10))
            dt_step = step_1idx - anneal_step
            lr_peak_bridge = 0.65 * base_lr
            lr_end_bridge = 0.02 * base_lr
            if dt_step <= ramp_steps:
                lr_start = 0.05 * base_lr
                return lr_start + (lr_peak_bridge - lr_start) * (dt_step / float(ramp_steps))
            prog_tail = (dt_step - ramp_steps) / float(max(1, tail_total - ramp_steps))
            return lr_end_bridge + 0.5 * (lr_peak_bridge - lr_end_bridge) * (1.0 + math.cos(math.pi * prog_tail))
        if is_r3_snap and anneal_step is not None and step_1idx > anneal_step:
            prog_tail = (step_1idx - anneal_step) / float(max(1, num_steps - anneal_step))
            lr_hi = 0.25 * base_lr
            lr_lo = 0.05 * base_lr
            return lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog_tail))
        prog = (step_1idx - 1) / float(max(1, num_steps))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    # Tail EMA shadow for R3 (for R3-SGDR, short non-lagging 0.985 EMA over final 400 steps 9601..10000)
    ema_params: Optional[Dict[str, torch.Tensor]] = None
    ema_decay = 0.985 if is_r3_sgdr else (0.996 if is_r3_opp else 0.995)
    ema_start_step = int(0.96 * num_steps) if is_r3_sgdr else int(0.88 * num_steps)

    params_list = [p for p in model.parameters() if p.requires_grad]
    param_shadow = _GpuSubsetParamShadow(params_list, scale_factor=1.0)

    eval_steps_set = set(_build_eval_schedule(num_steps, eval_every, anneal_step))
    probe_steps_set = {1, num_steps} | {s for s in range(probe_every, num_steps + 1, probe_every)}
    if anneal_step is not None:
        probe_steps_set.update({anneal_step, anneal_step + 1})

    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    out_caches: Dict[int, dict] = {}
    gpu_thermals: List[Dict[str, float]] = []
    snap_rel_dist = 0.0
    instant_switch_loss_jump = 0.0

    def _quick_dual_loss() -> float:
        was_tr = model.training
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for x_tok, x_1, t, eps in val_set[:4]:
                t_exp = t.view(-1, 1, 1)
                x_t = (1.0 - t_exp) * eps + t_exp * x_1
                logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
                ce_l = float(F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1)).item())
                x_l = float(F.mse_loss((1.0 - t_exp) * v_pred + x_t, x_1).item())
                tot += (ce_l + 2.0 * x_l) / 4.0
        if was_tr:
            model.train()
        return tot

    def eval_dual_at(step_idx: int, phase_str: str) -> None:
        rng_st = _save_rng_state()
        backup_weights = None
        try:
            was_tr = model.training
            model.eval()
            # If R3 EMA is active in final tail, evaluate EMA shadow weights cleanly
            if is_r3 and ema_params is not None and step_idx > ema_start_step:
                backup_weights = {k: p.detach().clone() for k, p in model.named_parameters()}
                with torch.no_grad():
                    for k, p in model.named_parameters():
                        if k in ema_params:
                            p.data.copy_(ema_params[k].to(p.dtype))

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
                    ).mean().item()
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
            if step_idx in (0, 1200, 5000, 8000, 8001, 10000) or step_idx % 2000 == 0:
                print(
                    f"[exp7B][{mode:28s}] step={step_idx:5d}/{num_steps} "
                    f"tot={tot_mean:.5f} ce={ce_mean:.4f} x={x_mean:.6f} "
                    f"v_hi={v_mse_hi:.5f} ode_l2={ode_l2:.5f}",
                    flush=True,
                )
            if was_tr:
                model.train()
        finally:
            if backup_weights is not None:
                with torch.no_grad():
                    for k, p in model.named_parameters():
                        if k in backup_weights:
                            p.data.copy_(backup_weights[k])
            _restore_rng_state(rng_st)

    with sync_free_nvfp4_sim():
        eval_dual_at(0, "bf16" if mode == "bf16" else "nvfp4")

        g_tr = torch.Generator(device=device).manual_seed(seed + 100)
        chk_tok_buf = torch.zeros(num_steps, device=device, dtype=torch.int64)
        chk_x1_buf = torch.zeros(num_steps, device=device, dtype=torch.float64)
        clean_step_times: List[float] = []

        for step in range(1, num_steps + 1):
            if anneal_step is not None and step == anneal_step + 1:
                rng_sw = _save_rng_state()
                loss_pre_sw = _quick_dual_loss()
                if is_r3_snap or is_r3_sgdr:
                    snap_rel_dist = _snap_dual_head_weights_to_nvfp4_grid(model)
                    if is_r3_sgdr:
                        for st_dict in opt.state.values():
                            if isinstance(st_dict, dict) and "exp_avg" in st_dict and torch.is_tensor(st_dict["exp_avg"]):
                                st_dict["exp_avg"].zero_()
                    print(
                        f"[exp7B][{mode}] R3 Grid Snap {'+ Momentum Flush ' if is_r3_sgdr else ''}applied at step {step} "
                        f"(mean sub-grid ||W-Q(W)||/||W|| = {snap_rel_dist*100:.2f}%)",
                        flush=True,
                    )
                elif is_r3_opp:
                    # Measure sub-grid accumulator norm WITHOUT destroying continuous FP32 master weights,
                    # and flush stale quantized first-order momentum exp_avg (m_t <- 0)!
                    rels_opp = []
                    with torch.no_grad():
                        for m_sub in model.modules():
                            if isinstance(m_sub, NVFP4SimulatedLinear) and m_sub.cfg.quant_fprop:
                                w_s = m_sub.weight.data
                                wq_s = nvfp4_quantize_2d(w_s)
                                rels_opp.append(
                                    float((w_s.float() - wq_s.float()).norm().item() / max(w_s.float().norm().item(), 1e-12))
                                )
                        for st_dict in opt.state.values():
                            if isinstance(st_dict, dict) and "exp_avg" in st_dict and torch.is_tensor(st_dict["exp_avg"]):
                                st_dict["exp_avg"].zero_()
                    snap_rel_dist = float(np.mean(rels_opp)) if rels_opp else 0.0
                    print(
                        f"[exp7B][{mode}] R3-OPP Preserved Master Weights (sub-grid ||W-Q(W)||/||W|| = {snap_rel_dist*100:.2f}%) "
                        f"+ Flushed Stale FP4 Momentum m_t at step {step}",
                        flush=True,
                    )
                _set_dual_head_quant_enabled(model, False)
                ms_eden_state["enabled"] = False
                loss_post_sw = _quick_dual_loss()
                instant_switch_loss_jump = float(loss_post_sw - loss_pre_sw)
                _restore_rng_state(rng_sw)
                print(
                    f"[exp7B][{mode}] Switch boundary step {step}: instant_loss_jump={instant_switch_loss_jump:+.6f} "
                    f"(pre={loss_pre_sw:.5f} -> post={loss_post_sw:.5f})",
                    flush=True,
                )

            cur_lr = lr_for_step(step, "backbone")
            for pg in opt.param_groups:
                pg["lr"] = lr_for_step(step, pg.get("group_role", "backbone"))

            in_anneal = anneal_step is not None and step > anneal_step
            phase_str = "bf16" if mode == "bf16" else ("bf16_anneal" if in_anneal else "nvfp4")

            x_tok, x_1, t, eps = _sample_dual_batch(g_tr, 32, device=device, stratified_t=False)
            chk_tok_buf[step - 1] = x_tok.sum()
            chk_x1_buf[step - 1] = x_1.double().sum()

            t_exp = t.view(-1, 1, 1)
            x_t = (1.0 - t_exp) * eps + t_exp * x_1
            is_probe = step in probe_steps_set
            gw_snapshot: Dict[str, torch.Tensor] = {}

            t_step0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
            ce_loss = F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1))
            x_pred = (1.0 - t_exp) * v_pred + x_t
            x_loss = F.mse_loss(x_pred, x_1)
            loss = ce_loss + 2.0 * x_loss
            loss.backward()

            if is_probe:
                for nm in PART_B_MONITORED_LAYERS:
                    g = model.get_submodule(nm).weight.grad
                    if g is not None:
                        gw_snapshot[nm] = g.detach().clone()

            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if is_r3 and step > ema_start_step:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = {k: p.detach().float().clone() for k, p in model.named_parameters()}
                    else:
                        for k, p in model.named_parameters():
                            ema_params[k].mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)

            upd_norm_t, upd_ratio_t = param_shadow.step_norm_and_update_tensors()
            # Single coalesced scalar read per step
            metrics_vec = torch.stack([
                loss.detach().float(),
                ce_loss.detach().float(),
                x_loss.detach().float(),
                gnorm_t.detach().float() if torch.is_tensor(gnorm_t) else torch.tensor(float(gnorm_t), device=device),
                upd_norm_t.float(),
                upd_ratio_t.float(),
            ]).cpu().tolist()
            step_time_sec = max(1e-6, time.perf_counter() - t_step0)

            tot_v, ce_v, x_v, gn_v, un_v, ur_v = metrics_vec
            if step > 10 and not is_probe:
                clean_step_times.append(step_time_sec)

            finite_ok = bool(math.isfinite(tot_v) and math.isfinite(gn_v) and math.isfinite(un_v))
            n_tok_step = int(x_tok[:, :-1].numel())
            per_step.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "phase": phase_str,
                    "train_total_loss": float(tot_v),
                    "train_ce_loss": float(ce_v),
                    "train_flow_loss": float(x_v),
                    "grad_norm": float(gn_v),
                    "was_clipped": bool(gn_v > 1.0) if math.isfinite(gn_v) else False,
                    "param_update_norm": float(un_v),
                    "update_to_weight_ratio": float(ur_v),
                    "step_time_sec": float(step_time_sec),
                    "samples_per_sec": float(32.0 / step_time_sec),
                    "tokens_per_sec": float(n_tok_step / step_time_sec),
                    "finite_ok": finite_ok,
                }
            )

            if is_probe:
                rng_st = _save_rng_state()
                try:
                    act_map: Dict[str, torch.Tensor] = {}
                    hooks = []
                    for nm in PART_B_MONITORED_LAYERS:
                        mod_sub = model.get_submodule(nm)
                        hooks.append(
                            mod_sub.register_forward_hook(
                                lambda _m, inp, _o, _nm=nm: act_map.__setitem__(
                                    _nm, inp[0].detach().reshape(-1, inp[0].shape[-1])[:512]
                                )
                            )
                        )
                    was_tr = model.training
                    model.eval()
                    with torch.no_grad():
                        xv0, x10, t0, eps0 = val_set[0]
                        xt0 = (1.0 - t0.view(-1, 1, 1)) * eps0 + t0.view(-1, 1, 1) * x10
                        _ = model.forward_dual(xv0[:, :-1], xt0, t0)
                    for h in hooks:
                        h.remove()
                    if was_tr:
                        model.train()

                    w2d = (mode != "naive")
                    gsr = mode not in ("bf16", "naive") and not in_anneal
                    layer_probe = {}
                    for nm in PART_B_MONITORED_LAYERS:
                        w_sub = model.get_submodule(nm).weight
                        layer_probe[nm] = _probe_tensor_triplet(
                            weight=w_sub,
                            act=act_map.get(nm),
                            grad=gw_snapshot.get(nm),
                            weight_2d=w2d,
                            grad_sr=gsr,
                        )
                    p_sum = _summarize_probe_layers(layer_probe)
                    p_sum["mean_ste_subgrid_drift_rel_fro"] = float(
                        np.mean([v["weight_rel_fro_err"] for v in layer_probe.values()])
                    )
                    tensor_probes.append(
                        {
                            "step": step,
                            "phase": phase_str,
                            "summary": p_sum,
                            "layers": layer_probe,
                        }
                    )
                    del act_map, gw_snapshot
                finally:
                    _restore_rng_state(rng_st)

            if step in eval_steps_set:
                eval_dual_at(step, phase_str)

            thermal_pace_guard(step, gpu_thermals, breather_sec=0.001, check_every=250, max_temp_c=75.0)

    # Deterministic data-order checksum across all 10,000 steps
    tok_list = chk_tok_buf.cpu().tolist()
    x1_list = chk_x1_buf.cpu().tolist()
    hasher = hashlib.sha256()
    for s_i, (tsum, xsum) in enumerate(zip(tok_list, x1_list), start=1):
        hasher.update(f"{s_i}:{tsum}:{xsum:.6f};".encode())
    data_checksum = hasher.hexdigest()

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    mean_step = float(np.mean(clean_step_times)) if clean_step_times else float(np.mean([r["step_time_sec"] for r in per_step]))
    med_step = float(np.median(clean_step_times)) if clean_step_times else mean_step
    stab = _compute_stability_10k(per_step, eval_history, is_part_a=False, anneal_step=anneal_step)
    stab["instant_switch_loss_jump"] = instant_switch_loss_jump

    summary = {
        "recipe": mode,
        "num_steps": num_steps,
        "anneal_step": anneal_step,
        "r3_snap_rel_dist": snap_rel_dist,
        "data_order_checksum": data_checksum,
        "all_finite": stab["all_finite"],
        "peak_vram_mib": peak_vram_mib,
        "mean_step_sec": mean_step,
        "median_step_sec": med_step,
        "mean_samples_per_sec": float(32.0 / mean_step),
        "mean_tokens_per_sec": float(per_step[0]["tokens_per_sec"] * (per_step[0]["step_time_sec"] / mean_step)),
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
        json.dump(summary, f)
    if mode == "bf16":
        torch.save({"caches": out_caches}, ref_pt)
    del model, opt, param_shadow, ema_params
    gc.collect()
    torch.cuda.empty_cache()
    return summary, (out_caches if mode == "bf16" else None)


def annotate_part_b_10k_gaps(recipes: Dict[str, dict]) -> None:
    bf_ev_by_step = {e["step"]: e for e in recipes["bf16"]["eval_history"]}
    for rname, rec in recipes.items():
        for ev in rec["eval_history"]:
            ref = bf_ev_by_step[ev["step"]]
            ev["rel_total_loss_gap"] = (ev["total_loss"] - ref["total_loss"]) / max(ref["total_loss"], 1e-12)
            ev["rel_ce_gap"] = (ev["ce_loss"] - ref["ce_loss"]) / max(ref["ce_loss"], 1e-12)
            ev["rel_x_loss_gap"] = (ev["flow_x_loss"] - ref["flow_x_loss"]) / max(ref["flow_x_loss"], 1e-12)
            ev["rel_v_mse_high_t_gap"] = (ev["v_mse_t_ge_075"] - ref["v_mse_t_ge_075"]) / max(ref["v_mse_t_ge_075"], 1e-12)
        fe = rec["final_eval"]
        fref = bf_ev_by_step[fe["step"]]
        rec["final_gaps_vs_bf16"] = {
            "delta_total_loss": fe["total_loss"] - fref["total_loss"],
            "rel_total_loss_gap": (fe["total_loss"] - fref["total_loss"]) / max(fref["total_loss"], 1e-12),
            "delta_ce": fe["ce_loss"] - fref["ce_loss"],
            "rel_ce_gap": (fe["ce_loss"] - fref["ce_loss"]) / max(fref["ce_loss"], 1e-12),
            "kl_div_vs_bf16": fe["kl_div_vs_bf16"],
            "delta_x_loss": fe["flow_x_loss"] - fref["flow_x_loss"],
            "rel_x_loss_gap": (fe["flow_x_loss"] - fref["flow_x_loss"]) / max(fref["flow_x_loss"], 1e-12),
            "delta_v_mse_high_t": fe["v_mse_t_ge_075"] - fref["v_mse_t_ge_075"],
            "rel_v_mse_high_t_gap": (fe["v_mse_t_ge_075"] - fref["v_mse_t_ge_075"]) / max(fref["v_mse_t_ge_075"], 1e-12),
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
        }


# ---------------------------------------------------------------------------
# PART A: 10,000-Step Real 783.9M WallOssMcore LIBERO-10 Training
# ---------------------------------------------------------------------------
def _cat_two_raw_b4(b0: dict, b1: dict) -> dict:
    """ deterministically merge two consecutive B=4 raw LIBERO-10 batches into one B=8 microbatch
    so B=8 x accum=2 processes the EXACT same 16 samples per optimizer step as B=4 x accum=4
    while cutting step wall-clock time by ~2x in safe 256px Eager mode (~15.2 GiB VRAM).
    """
    out = {}
    for k in b0:
        v0, v1 = b0[k], b1[k]
        if torch.is_tensor(v0):
            if v0.ndim >= 2 and v0.shape[1] != v1.shape[1]:
                max_l = max(v0.shape[1], v1.shape[1])
                pad_val = 151643 if k == "input_ids" else 0
                if v0.shape[1] < max_l:
                    v0 = F.pad(v0, (0, 0) * (v0.ndim - 2) + (0, max_l - v0.shape[1]), value=pad_val)
                if v1.shape[1] < max_l:
                    v1 = F.pad(v1, (0, 0) * (v1.ndim - 2) + (0, max_l - v1.shape[1]), value=pad_val)
            out[k] = torch.cat([v0, v1], dim=0)
        elif isinstance(v0, list):
            out[k] = v0 + v1
        else:
            out[k] = v0
    return out


def _configure_part_a_10k_recipe(model: nn.Module, recipe_name: str) -> Tuple[dict, bool, dict]:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import NVFP4BlockScaling

    if recipe_name == "bf16_baseline":
        return {"handles": [], "state": {"enabled": False}, "quant_param_names": []}, False, {
            "anneal_from_ratio": None,
            "is_r3": False,
            "description": "Unquantized BF16 reference (10,000 steps, B=8 x accum=2 = 16)",
        }

    is_naive = recipe_name in ("te_nvfp4_all_mot_naive_pad32", "te_nvfp4_naive_prefix_vit")
    rec = NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=is_naive,
        disable_2d_quantization=is_naive,
    )
    handles: List[_ToggleAutocastCtx] = []
    state = {"enabled": True}
    quant_param_names: List[str] = []

    is_r2_anneal = (recipe_name == "te_nvfp4_sr2d_prefix_vit_annealed")
    is_r3_snap = (recipe_name == "te_nvfp4_r3_grid_snap_tail")
    is_r3_opp = (recipe_name == "te_nvfp4_r3_opp_bridge")
    is_r3_sgdr = (recipe_name == "te_nvfp4_r3_sgdr")
    is_r3 = (is_r3_snap or is_r3_opp or is_r3_sgdr)

    for l_idx, lyr in enumerate(model.layers):
        ctx = _ToggleAutocastCtx(rec, enabled=True)
        lyr.fp8_p = ctx
        handles.append(ctx)
        for sub in ("p_qkv", "p_proj", "p_mlp.linear_fc1", "p_mlp.linear_fc2"):
            quant_param_names.append(f"layers.{l_idx}.{sub}.weight")

    for b_idx, blk in enumerate(model.visual.blocks):
        ctx = _ToggleAutocastCtx(rec, enabled=True)
        blk.fp8 = ctx
        handles.append(ctx)
        for sub in ("qkv", "proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            quant_param_names.append(f"visual.blocks.{b_idx}.{sub}.weight")

    pad_action = (recipe_name == "te_nvfp4_all_mot_naive_pad32")
    if pad_action:
        for l_idx, lyr in enumerate(model.layers):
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

    anneal_ratio = 0.80 if (is_r2_anneal or is_r3) else None
    return {"handles": handles, "state": state, "quant_param_names": quant_param_names}, pad_action, {
        "anneal_from_ratio": anneal_ratio,
        "is_r3": is_r3,
        "is_r3_snap": is_r3_snap,
        "is_r3_opp": is_r3_opp,
        "is_r3_sgdr": is_r3_sgdr,
        "description": recipe_name,
    }


def _snap_part_a_weights_to_nvfp4_2d_grid(model: nn.Module, opt, quant_param_names: List[str]) -> float:
    """R3 Zero-Shock Grid Snap on Megatron-Core WallOssMcore:
    Project both model BF16 weights AND optimizer FP32 `main_params` of the 32 quantized TE matrices
    onto their exact evaluated 2D NVFP4 grid `Q_2D(W)` at the cool-down handoff step `t_sw`,
    eliminating the 32-layer simultaneous ~8% sub-grid STE dark-matter jump!
    """
    from wall_mcore.training import walk_optimizers

    # Build mapping from BF16 param data_ptr / shape-order -> FP32 main_param in Float16OptimizerWithFloat16Params
    param_to_name = {id(p): n for n, p in model.named_parameters()}
    qset = set(quant_param_names)

    # Megatron Float16OptimizerWithFloat16Params stores float16_groups and fp32_from_float16_groups in 1-to-1 order!
    bf16_to_fp32_main: Dict[int, torch.Tensor] = {}
    f16_groups = getattr(opt, "float16_groups", None)
    fp32_groups = getattr(opt, "fp32_from_float16_groups", None)
    if f16_groups is not None and fp32_groups is not None:
        for g16, g32 in zip(f16_groups, fp32_groups):
            for p16, p32 in zip(g16, g32):
                bf16_to_fp32_main[id(p16)] = p32

    rels = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in qset and p.ndim == 2:
                p_main = bf16_to_fp32_main.get(id(p))
                src = p_main.float() if p_main is not None else p.float()
                wq = nvfp4_quantize_2d(src)
                rel = float((src - wq).norm().item() / max(src.norm().item(), 1e-12))
                rels.append(rel)
                p.data.copy_(wq.to(p.dtype))
                if p_main is not None:
                    p_main.data.copy_(wq.to(p_main.dtype))
    return float(np.mean(rels)) if rels else 0.0


def run_part_a_10k_recipe(
    recipe_name: str,
    *,
    num_steps: int = 10000,
    eval_every: int = 500,
    probe_every: int = 500,
    seed: int = 20261211,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> dict:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"part_a_10k_{recipe_name}.json")
    partial_path = os.path.join(cache_dir, f"part_a_10k_{recipe_name}.partial.json")
    bf16_ref_pt = os.path.join(cache_dir, "part_a_10k_bf16_baseline.json.ref.pt")

    if os.path.exists(cache_path):
        if recipe_name != "bf16_baseline" or os.path.exists(bf16_ref_pt):
            print(f"[exp7A][{recipe_name}] Already completed at {cache_path}", flush=True)
            with open(cache_path) as f:
                return json.load(f)

    bf16_cache_by_step = None
    bf16_prefix_logits_by_step = None
    if recipe_name != "bf16_baseline":
        if not os.path.exists(bf16_ref_pt):
            raise FileNotFoundError(
                f"Run bf16_baseline first so CRN reference caches exist at {bf16_ref_pt}"
            )
        refs = torch.load(bf16_ref_pt, map_location="cpu", weights_only=True)
        bf16_cache_by_step = refs["caches"]
        bf16_prefix_logits_by_step = refs["prefix_logits"]

    init_single_rank_nccl(seed=seed)

    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from wall_mcore.training import (
        _grad_norm_of,
        get_optimizer,
        make_ddp,
        walk_optimizers,
    )

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, opts, _ = build_walloss_model(data)
    tok = data["tok"]
    ctrl, pad_action, rmeta = _configure_part_a_10k_recipe(model, recipe_name)
    is_r3 = bool(rmeta["is_r3"])
    is_r3_snap = bool(rmeta.get("is_r3_snap", False))
    is_r3_opp = bool(rmeta.get("is_r3_opp", False))
    is_r3_sgdr = bool(rmeta.get("is_r3_sgdr", False))
    is_quant_recipe = (recipe_name != "bf16_baseline")
    te_mods = [m for m in model.modules() if hasattr(m, "is_first_microbatch")]

    ddp = make_ddp(model, opts, grad_reduce_fp32=True)
    base_lr = 5e-5
    min_lr = 5e-6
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

    num_warmup = max(1, int(0.05 * num_steps))  # 500-step warmup for 10,000-step horizon
    anneal_step = int(rmeta["anneal_from_ratio"] * num_steps) if rmeta["anneal_from_ratio"] else None
    opt_groups = [(g, g["lr"]) for og in walk_optimizers(opt) for g in og.param_groups]

    def set_step_lr(step_1idx: int) -> float:
        if step_1idx <= num_warmup:
            mult = step_1idx / float(num_warmup)
        elif (is_r3_opp or is_r3_sgdr) and anneal_step is not None and step_1idx > anneal_step:
            tail_total = max(1, num_steps - anneal_step)
            ramp_steps = max(1, min(80, tail_total // 12))
            dt_step = step_1idx - anneal_step
            mult_hi = 0.32 if is_r3_sgdr else 0.45
            mult_lo = 0.02 if is_r3_sgdr else 0.04
            if dt_step <= ramp_steps:
                mult_start = 0.10 if is_r3_sgdr else 0.08
                mult = mult_start + (mult_hi - mult_start) * (dt_step / float(ramp_steps))
            else:
                prog_tail = (dt_step - ramp_steps) / float(max(1, tail_total - ramp_steps))
                mult = mult_lo + 0.5 * (mult_hi - mult_lo) * (1.0 + math.cos(math.pi * prog_tail))
        elif is_r3_snap and anneal_step is not None and step_1idx > anneal_step:
            prog_tail = (step_1idx - anneal_step) / float(max(1, num_steps - anneal_step))
            mult = 0.06 + 0.5 * (0.22 - 0.06) * (1.0 + math.cos(math.pi * prog_tail))
        else:
            prog = min(1.0, (step_1idx - num_warmup) / float(max(1, num_steps - num_warmup)))
            end_r = min_lr / base_lr
            mult = end_r + (1.0 - end_r) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, blr in opt_groups:
            g["lr"] = blr * mult
        return base_lr * mult

    # Monitored parameter subset shadow on GPU (< 80 MiB, 0 PCIe traffic!)
    mon_params = [model.get_submodule(nm).weight for nm in PART_A_MONITORED_LAYERS]
    total_elems = sum(p.numel() for p in model.parameters())
    mon_elems = sum(p.numel() for p in mon_params)
    param_shadow = _GpuSubsetParamShadow(mon_params, scale_factor=float(total_elems) / max(1.0, float(mon_elems)))

    # Zero-VRAM CPU FP32 Full-Model Synchronous Polyak-Ruppert Tail EMA for R3 (steps 8500..10000)
    r3_ema: Optional[Dict[str, torch.Tensor]] = None
    r3_ema_start = int(0.85 * num_steps) if is_r3_sgdr else int(0.88 * num_steps)

    # Deterministic streaming iterator positioned after the 16 val_batches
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

    eval_steps_set = set(_build_eval_schedule(num_steps, eval_every, anneal_step))
    probe_steps_set = {1, num_steps} | {s for s in range(probe_every, num_steps + 1, probe_every)}
    if anneal_step is not None:
        probe_steps_set.update({anneal_step, anneal_step + 1})

    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    out_caches: Dict[int, dict] = {}
    out_prefix_logits: Dict[int, torch.Tensor] = {}
    gpu_thermals: List[Dict[str, float]] = []
    snap_rel_dist = 0.0
    instant_switch_loss_jump = 0.0

    def _quick_part_a_flow_loss() -> float:
        mk_q, _ = evaluate_walloss_crn(
            model, val_batches[:4], tok, pad_prefix=True, pad_action=pad_action, ref_cache=None, ode_batches=0
        )
        return float(mk_q["flow_loss"])

    def run_eval_at(step_idx: int, phase_str: str) -> None:
        rng_st = _save_rng_state()
        backup_w = None
        try:
            if is_r3 and r3_ema is not None and step_idx > r3_ema_start:
                backup_w = {}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in r3_ema:
                            backup_w[n] = p.detach().cpu()
                            p.data.copy_(r3_ema[n].to(device=p.device, dtype=p.dtype))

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
                f"[exp7A][{recipe_name:32s}] eval step={step_idx:5d}/{num_steps} "
                f"flow={mk['flow_loss']:.5f} v_hi={mk['v_mse_by_t_bucket']['t_075_100']:.4f} "
                f"ode_l2={mk['ode_10step_l2_vs_bf16']:.5f} p_ce={pm['prefix_ce_loss']:.4f} "
                f"p_kl={pm['prefix_kl_vs_bf16']:.4f}",
                flush=True,
            )
        finally:
            if backup_w is not None:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in backup_w:
                            p.data.copy_(backup_w[n].to(device=p.device, dtype=p.dtype))
            _restore_rng_state(rng_st)

    run_eval_at(0, "bf16" if recipe_name == "bf16_baseline" else "nvfp4")

    data_hasher = hashlib.sha256()
    clean_step_times: List[float] = []
    accum_steps = 2  # B=8 x accum=2 == effective_batch_size 16!

    for step in range(1, num_steps + 1):
        if anneal_step is not None and step == anneal_step + 1:
            rng_sw = _save_rng_state()
            loss_pre_sw = _quick_part_a_flow_loss()
            if is_r3_snap:
                snap_rel_dist = _snap_part_a_weights_to_nvfp4_2d_grid(model, opt, ctrl["quant_param_names"])
                print(
                    f"[exp7A][{recipe_name}] R3 Grid Snap at step {step} "
                    f"(mean ||W - Q_2D(W)||/||W|| = {snap_rel_dist*100:.2f}%)",
                    flush=True,
                )
            elif is_r3_opp or is_r3_sgdr:
                # Pretrained VLA Fine-Tuning Regime: preserve continuous FP32 main_params (which carry
                # pretrained Qwen2.5-VL + Wall-OSS sub-grid representations) & flush stale quantized
                # first-order momentum exp_avg (m_t <- 0) to eliminate post-switch trajectory overshoot!
                qset = set(ctrl["quant_param_names"])
                rels_a = []
                with torch.no_grad():
                    for nm_p, p_a in model.named_parameters():
                        if nm_p in qset and p_a.ndim == 2:
                            wq_a = nvfp4_quantize_2d(p_a.float())
                            rels_a.append(
                                float((p_a.float() - wq_a).norm().item() / max(p_a.float().norm().item(), 1e-12))
                            )
                    for leaf_opt in walk_optimizers(opt):
                        st_map = getattr(leaf_opt, "state", {})
                        for st_d in st_map.values():
                            if isinstance(st_d, dict) and "exp_avg" in st_d and torch.is_tensor(st_d["exp_avg"]):
                                st_d["exp_avg"].zero_()
                snap_rel_dist = float(np.mean(rels_a)) if rels_a else 0.0
                print(
                    f"[exp7A][{recipe_name}] R3 Pretrained Master Weights Preserved (||W-Q_2D(W)||/||W|| = {snap_rel_dist*100:.2f}%) "
                    f"+ Flushed Stale FP4 Momentum at step {step}",
                    flush=True,
                )
            for h in ctrl["handles"]:
                h.enabled = False
            ctrl["state"]["enabled"] = False
            loss_post_sw = _quick_part_a_flow_loss()
            instant_switch_loss_jump = float(loss_post_sw - loss_pre_sw)
            _restore_rng_state(rng_sw)
            print(
                f"[exp7A][{recipe_name}] Switch boundary step {step}: instant_flow_jump={instant_switch_loss_jump:+.6f} "
                f"(pre={loss_pre_sw:.5f} -> post={loss_post_sw:.5f})",
                flush=True,
            )

        in_anneal = anneal_step is not None and step > anneal_step
        phase_str = "bf16" if recipe_name == "bf16_baseline" else ("bf16_anneal" if in_anneal else "nvfp4")
        cur_lr = set_step_lr(step)

        # Fetch 4 deterministic B=4 raw batches (= 16 samples) and pair into 2 B=8 microbatches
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
        packed_mbs = [
            pack_batch_pad32(mb, tok, device="cuda", pad_prefix=True, pad_action=pad_action)
            for mb in mbs_b8
        ]
        del raw4, mbs_b8

        is_probe = step in probe_steps_set
        gw_snapshot: Dict[str, torch.Tensor] = {}

        t_step0 = time.perf_counter()
        ddp.zero_grad_buffer()
        opt.zero_grad()
        step_loss_gpu = torch.zeros((), device="cuda", dtype=torch.float32)

        quant_active_now = is_quant_recipe and (not in_anneal)
        for m_idx, pb in enumerate(packed_mbs):
            if quant_active_now:
                flag = (m_idx == 0)
                for tm in te_mods:
                    tm.is_first_microbatch = flag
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

        if is_r3 and step > r3_ema_start and (step % 10 == 0 or step == num_steps):
            ema_d_10 = 0.95  # equivalent to per-step 0.995^10, zero GPU VRAM footprint on CPU FP32
            with torch.no_grad():
                if r3_ema is None:
                    r3_ema = {
                        n: p.detach().float().cpu()
                        for n, p in model.named_parameters()
                        if p.is_floating_point()
                    }
                else:
                    for n, p in model.named_parameters():
                        if n in r3_ema:
                            r3_ema[n].mul_(ema_d_10).add_(p.detach().float().cpu(), alpha=1.0 - ema_d_10)

        upd_norm_t, upd_ratio_t = param_shadow.step_norm_and_update_tensors()
        scalars = torch.stack([step_loss_gpu, upd_norm_t.float(), upd_ratio_t.float()]).cpu().tolist()
        step_time_sec = max(1e-6, time.perf_counter() - t_step0)
        step_loss_val, upd_norm, upd_ratio = scalars

        if step > 10 and not is_probe:
            clean_step_times.append(step_time_sec)

        finite_ok = bool(
            math.isfinite(step_loss_val) and math.isfinite(grad_norm) and math.isfinite(upd_norm)
        )
        per_step.append(
            {
                "step": step,
                "lr": cur_lr,
                "phase": phase_str,
                "train_total_loss": float(step_loss_val),
                "train_ce_loss": None,
                "train_flow_loss": float(step_loss_val),
                "grad_norm": float(grad_norm),
                "was_clipped": bool(grad_norm > 1.0) if math.isfinite(grad_norm) else False,
                "param_update_norm": float(upd_norm),
                "update_to_weight_ratio": float(upd_ratio),
                "step_time_sec": float(step_time_sec),
                "samples_per_sec": float(16.0 / step_time_sec),
                "tokens_per_sec": float(step_real_tokens / step_time_sec),
                "finite_ok": finite_ok,
            }
        )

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
                p_sum = _summarize_probe_layers(layer_probe_dict)
                p_sum["mean_ste_subgrid_drift_rel_fro"] = float(
                    np.mean([v["weight_rel_fro_err"] for v in layer_probe_dict.values()])
                )
                tensor_probes.append(
                    {
                        "step": step,
                        "phase": phase_str,
                        "summary": p_sum,
                        "layers": layer_probe_dict,
                    }
                )
                del act_map, gw_snapshot
            finally:
                _restore_rng_state(rng_st)

        if step in eval_steps_set:
            run_eval_at(step, phase_str)

        # Save lightweight incremental progress every 1000 steps
        if step % 1000 == 0:
            t_last = gpu_thermals[-1] if gpu_thermals else query_gpu_thermals()
            med_now = float(np.median(clean_step_times[-500:])) if clean_step_times else step_time_sec
            print(
                f"[exp7A][{recipe_name:32s}] progress {step:5d}/{num_steps} "
                f"med_step={med_now*1e3:.1f}ms loss={step_loss_val:.5f} "
                f"temp={t_last.get('temp_c',0):.0f}C pwr={t_last.get('power_w',0):.0f}W",
                flush=True,
            )
            with open(partial_path, "w") as pf:
                json.dump({"recipe": recipe_name, "completed_step": step, "eval_history": eval_history}, pf)

        thermal_pace_guard(step, gpu_thermals, breather_sec=0.003, check_every=100, max_temp_c=75.0)

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    mean_step = float(np.mean(clean_step_times)) if clean_step_times else float(np.mean([r["step_time_sec"] for r in per_step]))
    med_step = float(np.median(clean_step_times)) if clean_step_times else mean_step
    stab = _compute_stability_10k(per_step, eval_history, is_part_a=True, anneal_step=anneal_step)
    stab["instant_switch_loss_jump"] = instant_switch_loss_jump

    summary = {
        "recipe": recipe_name,
        "meta": rmeta,
        "num_steps": num_steps,
        "anneal_step": anneal_step,
        "r3_snap_rel_dist": snap_rel_dist,
        "data_order_checksum": data_hasher.hexdigest(),
        "all_finite": stab["all_finite"],
        "peak_vram_mib": peak_vram_mib,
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
        json.dump(summary, f)
    if recipe_name == "bf16_baseline":
        torch.save({"caches": out_caches, "prefix_logits": out_prefix_logits}, bf16_ref_pt)
    if os.path.exists(partial_path):
        os.remove(partial_path)

    del ddp, opt, model, param_shadow, r3_ema, data, val_batches
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def annotate_part_a_10k_gaps(recipes: Dict[str, dict]) -> None:
    bf_ev_by_step = {e["step"]: e for e in recipes["bf16_baseline"]["eval_history"]}
    for rname, rec in recipes.items():
        for ev in rec["eval_history"]:
            ref = bf_ev_by_step[ev["step"]]
            ev["rel_flow_loss_gap"] = (ev["flow_loss"] - ref["flow_loss"]) / max(ref["flow_loss"], 1e-12)
            ev["rel_v_mse_high_t_gap"] = (
                ev["v_mse_by_t_bucket"]["t_075_100"] - ref["v_mse_by_t_bucket"]["t_075_100"]
            ) / max(ref["v_mse_by_t_bucket"]["t_075_100"], 1e-12)
            ev["rel_prefix_ce_gap"] = (ev["prefix_ce_loss"] - ref["prefix_ce_loss"]) / max(ref["prefix_ce_loss"], 1e-12)
        fe = rec["final_eval"]
        fref = bf_ev_by_step[fe["step"]]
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
        }


# ---------------------------------------------------------------------------
# Final Aggregation & 10k-Horizon R3 Diagnostic Audit
# ---------------------------------------------------------------------------
def finalize_exp7(
    *,
    num_steps: int = 10000,
    seed: int = 20261211,
    cache_dir: str = DEFAULT_CACHE_DIR,
    output_path: str = DEFAULT_OUT_PATH,
) -> dict:
    part_b_modes = [
        "bf16",
        "naive",
        "sr2d",
        "mixed_rht",
        "mixed_rht_annealed",
        "mixed_rht_r3_grid_snap_tail",
        "mixed_rht_r3_opp_bridge",
        "mixed_rht_r3_sgdr",
    ]
    part_b_recipes = {}
    for m in part_b_modes:
        p = os.path.join(cache_dir, f"part_b_10k_{m}.json")
        if os.path.exists(p):
            with open(p) as f:
                part_b_recipes[m] = json.load(f)
    annotate_part_b_10k_gaps(part_b_recipes)
    chk_b = {k: v["data_order_checksum"] for k, v in part_b_recipes.items()}
    assert len(set(chk_b.values())) == 1, f"Part B 10k data_order_checksum mismatch: {chk_b}"

    part_a_modes = [
        "bf16_baseline",
        "te_nvfp4_all_mot_naive_pad32",
        "te_nvfp4_sr2d_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit_annealed",
        "te_nvfp4_r3_grid_snap_tail",
        "te_nvfp4_r3_opp_bridge",
        "te_nvfp4_r3_sgdr",
    ]
    part_a_recipes = {}
    for m in part_a_modes:
        p = os.path.join(cache_dir, f"part_a_10k_{m}.json")
        if os.path.exists(p):
            with open(p) as f:
                part_a_recipes[m] = json.load(f)
    annotate_part_a_10k_gaps(part_a_recipes)
    chk_a = {k: v["data_order_checksum"] for k, v in part_a_recipes.items()}
    assert len(set(chk_a.values())) == 1, f"Part A 10k data_order_checksum mismatch: {chk_a}"

    # Evaluate 10k-Horizon Trigger Gates & R3 Theory Iteration Evidence
    r1_a = part_a_recipes["te_nvfp4_sr2d_prefix_vit"]
    r2_a = part_a_recipes["te_nvfp4_sr2d_prefix_vit_annealed"]
    r3_a = (
        part_a_recipes.get("te_nvfp4_r3_sgdr")
        or part_a_recipes.get("te_nvfp4_r3_opp_bridge")
        or part_a_recipes.get("te_nvfp4_r3_grid_snap_tail")
    )

    r1_b = part_b_recipes["mixed_rht"]
    r2_b = part_b_recipes["mixed_rht_annealed"]
    r3_b = (
        part_b_recipes.get("mixed_rht_r3_sgdr")
        or part_b_recipes.get("mixed_rht_r3_opp_bridge")
        or part_b_recipes.get("mixed_rht_r3_grid_snap_tail")
    )

    r3_diagnostics = {
        "horizon_steps": num_steps,
        "part_b_findings": {
            "r1_pure_nvfp4_10k_gaps": r1_b["final_gaps_vs_bf16"],
            "r2_hard_cooldown_10k_gaps": r2_b["final_gaps_vs_bf16"],
            "r2_switch_shock_loss_jump": r2_b["stability_summary"]["switch_eval_loss_jump"],
            "r2_switch_grad_jump_ratio": r2_b["stability_summary"]["switch_grad_norm_jump_ratio"],
            "r3_grid_snap_10k_gaps": r3_b["final_gaps_vs_bf16"] if r3_b else None,
            "r3_switch_shock_loss_jump": r3_b["stability_summary"]["switch_eval_loss_jump"] if r3_b else None,
            "r3_subgrid_dark_matter_snapped": r3_b["r3_snap_rel_dist"] if r3_b else None,
        },
        "part_a_findings": {
            "r1_pure_nvfp4_10k_gaps": r1_a["final_gaps_vs_bf16"],
            "r2_hard_cooldown_10k_gaps": r2_a["final_gaps_vs_bf16"],
            "r2_switch_shock_loss_jump": r2_a["stability_summary"]["switch_eval_loss_jump"],
            "r2_switch_grad_jump_ratio": r2_a["stability_summary"]["switch_grad_norm_jump_ratio"],
            "r3_grid_snap_10k_gaps": r3_a["final_gaps_vs_bf16"] if r3_a else None,
            "r3_switch_shock_loss_jump": r3_a["stability_summary"]["switch_eval_loss_jump"] if r3_a else None,
            "r3_subgrid_dark_matter_snapped": r3_a["r3_snap_rel_dist"] if r3_a else None,
            "nvfp4_vs_bf16_eager_speedup": float(
                part_a_recipes["bf16_baseline"]["median_step_sec"] / r1_a["median_step_sec"]
            ),
        },
    }

    payload = {
        "meta": {
            "experiment": "exp7_10k_long_horizon",
            "seed": seed,
            "num_steps": num_steps,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NVIDIA GeForce RTX 5090 Laptop GPU",
            "part_a_effective_batch_size": 16,
            "part_a_micro_batch_x_accum": "8x2",
            "part_b_batch_size": 32,
            "total_samples_per_part_a_recipe": num_steps * 16,
            "total_samples_per_part_b_recipe": num_steps * 32,
        },
        "part_a_walloss_libero10_10k": {
            "num_steps": num_steps,
            "data_order_checksums": chk_a,
            "monitored_layers": PART_A_MONITORED_LAYERS,
            "recipes": part_a_recipes,
        },
        "part_b_dual_head_10k": {
            "num_steps": num_steps,
            "data_order_checksums": chk_b,
            "monitored_layers": PART_B_MONITORED_LAYERS,
            "recipes": part_b_recipes,
        },
        "r3_10k_horizon_diagnostics": r3_diagnostics,
    }
    # Compact float rounding on 10,000-step per_step arrays so JSON stays < 25 MB (GitHub-friendly)
    for sec in (part_a_recipes, part_b_recipes):
        for rec in sec.values():
            for row in rec.get("per_step", []):
                for fk in ("lr", "train_total_loss", "train_ce_loss", "train_flow_loss",
                           "grad_norm", "param_update_norm", "update_to_weight_ratio",
                           "step_time_sec", "samples_per_sec", "tokens_per_sec"):
                    if isinstance(row.get(fk), float):
                        row[fk] = round(row[fk], 7)
    with open(output_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[exp7] Wrote complete 10,000-step dataset -> {output_path}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["part_b", "part_a", "finalize"])
    ap.add_argument("--recipe", type=str, default="all")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--output", type=str, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()

    apply_hardware_safety_interlocks(mem_fraction=0.76)

    if args.stage == "part_b":
        g_val = torch.Generator(device="cuda").manual_seed(args.seed + 8888)
        val_set_b = [_sample_dual_batch(g_val, 32, device="cuda", stratified_t=True) for _ in range(8)]
        modes = (
            [
                "bf16",
                "naive",
                "sr2d",
                "mixed_rht",
                "mixed_rht_annealed",
                "mixed_rht_r3_grid_snap_tail",
            ]
            if args.recipe == "all"
            else [m.strip() for m in args.recipe.split(",")]
        )
        # Ensure bf16 reference is loaded first
        bf_caches = None
        if "bf16" not in modes:
            _, bf_caches = run_part_b_10k_recipe(
                "bf16", val_set_b, num_steps=args.steps, eval_every=args.eval_every,
                probe_every=args.probe_every, seed=args.seed, cache_dir=args.cache_dir,
            )
        recs = {}
        for m in modes:
            s, c = run_part_b_10k_recipe(
                m, val_set_b, num_steps=args.steps, eval_every=args.eval_every,
                probe_every=args.probe_every, seed=args.seed, bf16_caches=bf_caches,
                cache_dir=args.cache_dir,
            )
            if m == "bf16":
                bf_caches = c
            recs[m] = s
        if "bf16" not in recs:
            with open(os.path.join(args.cache_dir, "part_b_10k_bf16.json")) as f:
                recs["bf16"] = json.load(f)
        annotate_part_b_10k_gaps(recs)
        for m, r in recs.items():
            print(f"[exp7B SUMMARY] {m:28s}: gaps={r['final_gaps_vs_bf16']} | shock={r['stability_summary']['switch_eval_loss_jump']:+.6f}", flush=True)
    elif args.stage == "part_a":
        if args.recipe == "all":
            raise ValueError("Run Part A one recipe per process (--recipe <name>) for maximum WSL2 memory hygiene.")
        run_part_a_10k_recipe(
            args.recipe,
            num_steps=args.steps,
            eval_every=args.eval_every,
            probe_every=args.probe_every,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
    elif args.stage == "finalize":
        finalize_exp7(
            num_steps=args.steps,
            seed=args.seed,
            cache_dir=args.cache_dir,
            output_path=args.output,
        )

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
