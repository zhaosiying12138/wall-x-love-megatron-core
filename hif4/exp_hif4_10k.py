"""Full 10,000-step SM120 HiFloat4 (HiF4) training run on 783.9M WallOssMcore (LIBERO-10, 256px).

Strictly aligned with `nvfp4/exp7_10k_long_horizon.py` Part A:
  - `num_steps=10000`, `effective_batch_size=16` (`B=8 x accum=2`), `resolution=256`, `seed=20261211`
  - `num_warmup=500`, `base_lr=5e-5`, `min_lr=5e-6`, cosine decay
  - `mb_seed = seed + 50000 + step * 16 + m_idx`
  - Exact 29-point `_build_eval_schedule(10000, 500, None)` CRN & open-loop ODE + Prefix LM eval
  - `PART_A_MONITORED_LAYERS` HiF4 tensor probes every 500 steps
  - `annotate_part_a_10k_gaps` against read-only `exp7_cache/part_a_10k_bf16_baseline.json` + `.ref.pt`
  - Incremental `.partial.json` checkpoints every 500 steps
  - Hardware safety: `set_per_process_memory_fraction(0.76, device=0)`, thermal pacing (`>= 75C`),
    zero spin-warmup loops, and selective attention recompute guard near 76% VRAM cap.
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
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hif4.exp_hif4_ablations import (
    _enable_attn_recompute_if_vram_high,
    capture_hif4_activations,
    probe_hif4_triplet,
    summarize_hif4_probes,
)
from hif4.hif4_linear import HiF4RecipeConfig, _RECIPE_PRESETS, patch_walloss_hif4

DEFAULT_RESULTS_DIR = os.environ.get("WXLM_HIF4_RESULTS", str(_REPO_ROOT / "results" / "hif4"))
DEFAULT_EXP7_CACHE_DIR = os.environ.get(
    "WXLM_EXP7_CACHE",
    "/home/zhaosiying/teamwork_projects/nvfp4_training_blog/experiments/results/exp7_cache",
)
DEFAULT_OUT_PATH = os.path.join(DEFAULT_RESULTS_DIR, "part_a_10k_hif4.json")


def annotate_hif4_10k_gaps(hif4_summary: dict, bf16_baseline: dict) -> None:
    """Compute exact aligned gaps vs read-only exp7_cache BF16 baseline (mirrors `annotate_part_a_10k_gaps`)."""
    bf_ev_by_step = {e["step"]: e for e in bf16_baseline["eval_history"]}
    for ev in hif4_summary["eval_history"]:
        ref = bf_ev_by_step[ev["step"]]
        ev["rel_flow_loss_gap"] = (ev["flow_loss"] - ref["flow_loss"]) / max(ref["flow_loss"], 1e-12)
        ev["rel_v_mse_high_t_gap"] = (
            ev["v_mse_by_t_bucket"]["t_075_100"] - ref["v_mse_by_t_bucket"]["t_075_100"]
        ) / max(ref["v_mse_by_t_bucket"]["t_075_100"], 1e-12)
        ev["rel_prefix_ce_gap"] = (ev["prefix_ce_loss"] - ref["prefix_ce_loss"]) / max(ref["prefix_ce_loss"], 1e-12)

    fe = hif4_summary["final_eval"]
    fref = bf_ev_by_step[fe["step"]]
    hif4_summary["final_gaps_vs_bf16"] = {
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


def _compact_round_per_step(per_step: List[dict]) -> None:
    """Compact float rounding on 10,000-step per_step arrays so JSON stays < 25 MB (GitHub-friendly)."""
    for row in per_step:
        for fk in (
            "lr", "train_total_loss", "train_ce_loss", "train_flow_loss",
            "grad_norm", "param_update_norm", "update_to_weight_ratio",
            "step_time_sec", "samples_per_sec", "tokens_per_sec",
        ):
            if isinstance(row.get(fk), float):
                row[fk] = round(row[fk], 7)


def run_hif4_10k(
    recipe_name: str = "all_linear",
    *,
    num_steps: int = 10000,
    eval_every: int = 500,
    probe_every: int = 500,
    seed: int = 20261211,
    exp7_cache_dir: str = DEFAULT_EXP7_CACHE_DIR,
    output_path: str = DEFAULT_OUT_PATH,
    save_weights_path: Optional[str] = None,
    force: bool = False,
) -> dict:
    from nvfp4.exp6_long_horizon_training import (
        PART_A_MONITORED_LAYERS,
        _eval_prefix_lm_probe,
        _restore_rng_state,
        _save_rng_state,
    )
    from nvfp4.exp7_10k_long_horizon import (
        _GpuSubsetParamShadow,
        _build_eval_schedule,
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
    from wall_mcore.training import _grad_norm_of, get_optimizer, make_ddp, walk_optimizers
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads

    apply_hardware_safety_interlocks(mem_fraction=0.76)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    partial_path = output_path[:-5] + ".partial.json" if output_path.endswith(".json") else output_path + ".partial.json"

    if (not force) and os.path.exists(output_path):
        print(f"[hif4_10k] Already completed at {output_path}", flush=True)
        with open(output_path) as f:
            return json.load(f)

    bf16_json_path = os.path.join(exp7_cache_dir, "part_a_10k_bf16_baseline.json")
    bf16_ref_pt = os.path.join(exp7_cache_dir, "part_a_10k_bf16_baseline.json.ref.pt")
    if not os.path.exists(bf16_json_path) or not os.path.exists(bf16_ref_pt):
        raise FileNotFoundError(
            f"Read-only exp7_cache BF16 reference files missing at {exp7_cache_dir}"
        )

    with open(bf16_json_path) as f:
        bf16_baseline = json.load(f)
    refs = torch.load(bf16_ref_pt, map_location="cpu", weights_only=True)
    bf16_cache_by_step = refs["caches"]
    bf16_prefix_logits_by_step = refs["prefix_logits"]

    init_single_rank_nccl(seed=seed)

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, opts, _ = build_walloss_model(data)
    tok = data["tok"]
    recipe_cfg = HiF4RecipeConfig.from_name(recipe_name)
    patch_info = patch_walloss_hif4(model, recipe_cfg)
    hif4_mods = [m for m in model.modules() if hasattr(m, "is_first_microbatch")]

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
    opt_groups = [(g, g["lr"]) for og in walk_optimizers(opt) for g in og.param_groups]

    def set_step_lr(step_1idx: int) -> float:
        if step_1idx <= num_warmup:
            mult = step_1idx / float(num_warmup)
        else:
            prog = min(1.0, (step_1idx - num_warmup) / float(max(1, num_steps - num_warmup)))
            end_r = min_lr / base_lr
            mult = end_r + (1.0 - end_r) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, blr in opt_groups:
            g["lr"] = blr * mult
        return base_lr * mult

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

    eval_steps_set = set(_build_eval_schedule(num_steps, eval_every, None))
    probe_steps_set = {1, num_steps} | {s for s in range(probe_every, num_steps + 1, probe_every)}

    eval_history: List[dict] = []
    per_step: List[dict] = []
    tensor_probes: List[dict] = []
    gpu_thermals: List[Dict[str, float]] = []

    def run_eval_at(step_idx: int) -> None:
        if torch.cuda.memory_reserved() > 16.5 * (1024 ** 3):
            torch.cuda.empty_cache()
        rng_st = _save_rng_state()
        try:
            ref_k = bf16_cache_by_step.get(step_idx)
            mk, _ = evaluate_walloss_crn(
                model,
                val_batches,
                tok,
                pad_prefix=False,
                pad_action=False,
                ref_cache=ref_k,
                ode_batches=4,
            )
            ref_plog = bf16_prefix_logits_by_step.get(step_idx)
            pm, _ = _eval_prefix_lm_probe(
                model,
                val_batches,
                tok,
                pad_prefix=False,
                pad_action=False,
                bf16_ref_logits=ref_plog,
                kl_batches=4,
            )
            rec_eval = {"step": step_idx, "phase": "hif4", **mk, **pm}
            eval_history.append(rec_eval)
            print(
                f"[hif4_10k][{recipe_name:18s}] eval step={step_idx:5d}/{num_steps} "
                f"flow={mk['flow_loss']:.5f} v_hi={mk['v_mse_by_t_bucket']['t_075_100']:.4f} "
                f"ode_l2={mk['ode_10step_l2_vs_bf16']:.5f} mae_gt={mk['ode_10step_mae_vs_gt']:.4f} "
                f"p_ce={pm['prefix_ce_loss']:.4f} p_kl={pm['prefix_kl_vs_bf16']:.4f}",
                flush=True,
            )
        finally:
            _restore_rng_state(rng_st)

    run_eval_at(0)

    data_hasher = hashlib.sha256()
    clean_step_times: List[float] = []
    accum_steps = 2  # B=8 x accum=2 == effective_batch_size 16
    grad_sr = recipe_cfg.sr_mode in ("grad", "all")
    recompute_triggered = False

    for step in range(1, num_steps + 1):
        cur_lr = set_step_lr(step)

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
                "lr": cur_lr,
                "phase": "hif4",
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
                        "phase": "hif4",
                        "summary": summarize_hif4_probes(layer_probe_dict),
                        "layers": layer_probe_dict,
                    }
                )
                del act_map, gw_snapshot
            finally:
                _restore_rng_state(rng_st)

        if step in eval_steps_set:
            run_eval_at(step)

        if step % 500 == 0:
            t_last = gpu_thermals[-1] if gpu_thermals else query_gpu_thermals()
            med_now = float(np.median(clean_step_times[-500:])) if clean_step_times else step_time_sec
            print(
                f"[hif4_10k][{recipe_name:18s}] progress {step:5d}/{num_steps} "
                f"med_step={med_now*1e3:.1f}ms loss={step_loss_val:.5f} "
                f"temp={t_last.get('temp_c',0):.0f}C pwr={t_last.get('power_w',0):.0f}W",
                flush=True,
            )
            with open(partial_path, "w") as pf:
                json.dump(
                    {"recipe": recipe_name, "completed_step": step, "eval_history": eval_history},
                    pf,
                )

        thermal_pace_guard(step, gpu_thermals, breather_sec=0.003, check_every=100, max_temp_c=75.0)

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    mean_step = float(np.mean(clean_step_times)) if clean_step_times else float(np.mean([r["step_time_sec"] for r in per_step]))
    med_step = float(np.median(clean_step_times)) if clean_step_times else mean_step
    stab = _compute_stability_10k(per_step, eval_history, is_part_a=True, anneal_step=None)
    stab["instant_switch_loss_jump"] = 0.0

    data_checksum = data_hasher.hexdigest()
    bf16_checksum = bf16_baseline.get("data_order_checksum")
    if num_steps == bf16_baseline.get("num_steps") and bf16_checksum and data_checksum != bf16_checksum:
        raise AssertionError(
            f"data_order_checksum mismatch vs exp7_cache BF16 baseline: {data_checksum} != {bf16_checksum}"
        )

    _compact_round_per_step(per_step)

    summary = {
        "recipe": f"hif4_{recipe_name}",
        "meta": {
            "anneal_from_ratio": None,
            "is_r3": False,
            "recompute_triggered": recompute_triggered,
            "description": f"SM120 HiFloat4 coarse-grained recipe={recipe_name} (10,000 steps, B=8 x accum=2 = 16, no annealing)",
            "hif4_patch_info": patch_info,
        },
        "num_steps": num_steps,
        "anneal_step": None,
        "r3_snap_rel_dist": 0.0,
        "data_order_checksum": data_checksum,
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
    if num_steps == bf16_baseline.get("num_steps"):
        annotate_hif4_10k_gaps(summary, bf16_baseline)

    with open(output_path, "w") as f:
        json.dump(summary, f, separators=(",", ":"))
    print(f"[hif4_10k] Wrote 10k result -> {output_path}", flush=True)

    if save_weights_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_weights_path)), exist_ok=True)
        torch.save(model.state_dict(), save_weights_path)
        print(f"[hif4_10k] Saved final weights -> {save_weights_path}", flush=True)

    if os.path.exists(partial_path):
        os.remove(partial_path)

    del ddp, opt, model, param_shadow, data, val_batches, refs
    gc.collect()
    torch.cuda.empty_cache()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="10,000-step SM120 HiFloat4 training on WallOssMcore")
    ap.add_argument("--recipe", type=str, default="all_linear", choices=list(_RECIPE_PRESETS.keys()))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--exp7-cache-dir", type=str, default=DEFAULT_EXP7_CACHE_DIR)
    ap.add_argument("--output", type=str, default=DEFAULT_OUT_PATH)
    ap.add_argument("--save-weights", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_hif4_10k(
        recipe_name=args.recipe,
        num_steps=args.steps,
        eval_every=args.eval_every,
        probe_every=args.probe_every,
        seed=args.seed,
        exp7_cache_dir=args.exp7_cache_dir,
        output_path=args.output,
        save_weights_path=args.save_weights,
        force=args.force,
    )


if __name__ == "__main__":
    main()
