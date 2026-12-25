"""Aligned 10,000-step CRN & 10-step ODE Open-Loop Evaluation and Comparison Builder.

Primary mode (CPU-only safe, zero GPU required):
  Loads `results/hif4/part_a_10k_hif4.json` and read-only `exp7_cache` Part A BF16 & NVFP4 JSONs
  to compute aligned summary tables & open-loop action / velocity / prefix-LM metrics into:
    `/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif4_10k_comparison.json`
    (and `results/hif4/hif4_10k_comparison.json`).

Optional checkpoint evaluation mode (`--ckpt-weights <path.pt>`):
  Loads a saved WallOssMcore state_dict (optionally patched with `--hif4`), runs exact 16-batch
  CRN + 10-step Euler ODE rollout + Prefix LM probe against read-only `exp7_cache` step-10k BF16
  reference tensors, and reports open-loop metrics.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_RESULTS_DIR = os.environ.get("WXLM_HIF4_RESULTS", str(_REPO_ROOT / "results" / "hif4"))
DEFAULT_HIF4_10K_JSON = os.path.join(DEFAULT_RESULTS_DIR, "part_a_10k_hif4.json")
DEFAULT_EXP7_CACHE_DIR = os.environ.get(
    "WXLM_EXP7_CACHE",
    "/home/zhaosiying/teamwork_projects/nvfp4_training_blog/experiments/results/exp7_cache",
)
DEFAULT_COMPARISON_OUT = "/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif4_10k_comparison.json"

EXP7_PART_A_FILES = {
    "bf16_baseline": "part_a_10k_bf16_baseline.json",
    "te_nvfp4_all_mot_naive_pad32": "part_a_10k_te_nvfp4_all_mot_naive_pad32.json",
    "te_nvfp4_sr2d_prefix_vit": "part_a_10k_te_nvfp4_sr2d_prefix_vit.json",
    "te_nvfp4_sr2d_prefix_vit_annealed": "part_a_10k_te_nvfp4_sr2d_prefix_vit_annealed.json",
    "te_nvfp4_r3_sgdr": "part_a_10k_te_nvfp4_r3_sgdr.json",
}


def _extract_run_summary(name: str, data: dict, bf16_ref: dict) -> Dict[str, Any]:
    fe = data["final_eval"]
    bf_fe = bf16_ref["final_eval"]
    stab = data.get("stability_summary", {})
    bf_med = float(bf16_ref["median_step_sec"])
    med = float(data["median_step_sec"])

    gaps = data.get("final_gaps_vs_bf16")
    if gaps is None:
        gaps = {
            "delta_flow_loss": fe["flow_loss"] - bf_fe["flow_loss"],
            "rel_flow_loss_gap": (fe["flow_loss"] - bf_fe["flow_loss"]) / max(bf_fe["flow_loss"], 1e-12),
            "delta_v_mse_overall": fe["v_mse_overall"] - bf_fe["v_mse_overall"],
            "rel_v_mse_overall_gap": (fe["v_mse_overall"] - bf_fe["v_mse_overall"]) / max(bf_fe["v_mse_overall"], 1e-12),
            "delta_v_mse_high_t": fe["v_mse_by_t_bucket"]["t_075_100"] - bf_fe["v_mse_by_t_bucket"]["t_075_100"],
            "rel_v_mse_high_t_gap": (
                fe["v_mse_by_t_bucket"]["t_075_100"] - bf_fe["v_mse_by_t_bucket"]["t_075_100"]
            ) / max(bf_fe["v_mse_by_t_bucket"]["t_075_100"], 1e-12),
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
            "ode_10step_rel_l2_vs_bf16": fe["ode_10step_rel_l2_vs_bf16"],
            "ode_10step_mae_vs_gt_delta": fe["ode_10step_mae_vs_gt"] - bf_fe["ode_10step_mae_vs_gt"],
            "delta_prefix_ce_loss": fe["prefix_ce_loss"] - bf_fe["prefix_ce_loss"],
            "rel_prefix_ce_gap": (fe["prefix_ce_loss"] - bf_fe["prefix_ce_loss"]) / max(bf_fe["prefix_ce_loss"], 1e-12),
            "prefix_kl_vs_bf16": fe["prefix_kl_vs_bf16"],
        }

    eval_curve = [
        {
            "step": e["step"],
            "phase": e.get("phase"),
            "flow_loss": e["flow_loss"],
            "v_mse_overall": e["v_mse_overall"],
            "v_mse_t_ge_075": e["v_mse_by_t_bucket"]["t_075_100"],
            "v_cos_vs_bf16": e["v_cos_vs_bf16"],
            "ode_10step_mae_vs_gt": e["ode_10step_mae_vs_gt"],
            "ode_10step_l2_vs_bf16": e["ode_10step_l2_vs_bf16"],
            "prefix_ce_loss": e["prefix_ce_loss"],
            "prefix_kl_vs_bf16": e["prefix_kl_vs_bf16"],
        }
        for e in data.get("eval_history", [])
    ]

    probes = [
        {"step": p["step"], "phase": p.get("phase"), "summary": p.get("summary", {})}
        for p in data.get("tensor_probes", [])
    ]

    return {
        "name": name,
        "recipe": data.get("recipe", name),
        "meta": data.get("meta", {}),
        "num_steps": data.get("num_steps"),
        "anneal_step": data.get("anneal_step"),
        "data_order_checksum": data.get("data_order_checksum"),
        "all_finite": data.get("all_finite"),
        "peak_vram_mib": data.get("peak_vram_mib"),
        "mean_step_sec": data.get("mean_step_sec"),
        "median_step_sec": med,
        "speedup_vs_bf16": float(bf_med / max(med, 1e-9)),
        "mean_samples_per_sec": data.get("mean_samples_per_sec"),
        "mean_tokens_per_sec": data.get("mean_tokens_per_sec"),
        "final_eval": {
            "flow_loss": fe["flow_loss"],
            "ode_10step_mae_vs_gt": fe["ode_10step_mae_vs_gt"],
            "ode_per_dof_mae": fe["ode_per_dof_mae"],
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
            "ode_10step_rel_l2_vs_bf16": fe["ode_10step_rel_l2_vs_bf16"],
            "v_mse_overall": fe["v_mse_overall"],
            "v_mse_by_t_bucket": fe["v_mse_by_t_bucket"],
            "v_cos_vs_bf16": fe["v_cos_vs_bf16"],
            "prefix_ce_loss": fe["prefix_ce_loss"],
            "prefix_kl_vs_bf16": fe["prefix_kl_vs_bf16"],
        },
        "final_gaps_vs_bf16": gaps,
        "stability_summary": stab,
        "eval_curve": eval_curve,
        "tensor_probes_summary": probes,
    }


def build_10k_comparison(
    *,
    hif4_json_path: str = DEFAULT_HIF4_10K_JSON,
    exp7_cache_dir: str = DEFAULT_EXP7_CACHE_DIR,
    out_paths: Optional[List[str]] = None,
) -> dict:
    """Load HiF4 10k JSON and read-only exp7_cache Part A baselines to build aligned comparison."""
    loaded: Dict[str, dict] = {}
    for name, fname in EXP7_PART_A_FILES.items():
        p = os.path.join(exp7_cache_dir, fname)
        if os.path.exists(p):
            with open(p) as f:
                loaded[name] = json.load(f)

    if "bf16_baseline" not in loaded:
        raise FileNotFoundError(f"Missing BF16 baseline in {exp7_cache_dir}")

    if os.path.exists(hif4_json_path):
        with open(hif4_json_path) as f:
            loaded["hif4_10k"] = json.load(f)
    else:
        raise FileNotFoundError(f"Missing HiF4 10k result JSON at {hif4_json_path}")

    bf16_ref = loaded["bf16_baseline"]
    chks = {k: v.get("data_order_checksum") for k, v in loaded.items()}
    if len(set(chks.values())) > 1:
        raise AssertionError(f"10k data_order_checksum mismatch across baselines: {chks}")

    recipes = {}
    for k, d in loaded.items():
        recipes[k] = _extract_run_summary(k, d, bf16_ref)

    nvfp4_r1 = recipes.get("te_nvfp4_sr2d_prefix_vit")
    hif4_rec = recipes["hif4_10k"]
    cross_precision = {
        "hif4_speedup_vs_bf16": hif4_rec["speedup_vs_bf16"],
        "hif4_speedup_vs_nvfp4_r1": (
            float(nvfp4_r1["median_step_sec"] / max(hif4_rec["median_step_sec"], 1e-9))
            if nvfp4_r1 else None
        ),
        "hif4_vram_delta_vs_bf16_mib": float(hif4_rec["peak_vram_mib"] - bf16_ref["peak_vram_mib"]),
        "hif4_vram_delta_vs_nvfp4_r1_mib": (
            float(hif4_rec["peak_vram_mib"] - nvfp4_r1["peak_vram_mib"])
            if nvfp4_r1 else None
        ),
    }

    payload = {
        "meta": {
            "experiment": "hif4_10k_comparison",
            "model": "WallOssMcore",
            "dataset": "LIBERO-10",
            "resolution": 256,
            "num_steps": bf16_ref.get("num_steps", 10000),
            "data_order_checksums": chks,
            "hif4_source": hif4_json_path,
            "exp7_cache_source": exp7_cache_dir,
        },
        "cross_precision_summary": cross_precision,
        "recipes": recipes,
    }

    targets = out_paths or [
        DEFAULT_COMPARISON_OUT,
        os.path.join(DEFAULT_RESULTS_DIR, "hif4_10k_comparison.json"),
    ]
    for path in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[eval_open_loop] Wrote 10k comparison -> {path}", flush=True)
    return payload


def evaluate_checkpoint_open_loop(
    ckpt_weights: str,
    *,
    use_hif4: bool = False,
    hif4_recipe: str = "all_linear",
    eval_step: int = 10000,
    seed: int = 20261211,
    exp7_cache_dir: str = DEFAULT_EXP7_CACHE_DIR,
    out_json: Optional[str] = None,
) -> dict:
    """Standalone GPU open-loop evaluation of a saved WallOssMcore state_dict on the 16 CRN batches."""
    import torch
    from hif4.hif4_linear import HiF4RecipeConfig, patch_walloss_hif4
    from nvfp4.exp6_long_horizon_training import _eval_prefix_lm_probe
    from nvfp4.exp7_10k_long_horizon import apply_hardware_safety_interlocks, init_single_rank_nccl
    from nvfp4.walloss_utils import build_walloss_model, evaluate_walloss_crn, load_walloss_data, make_crn_batches

    apply_hardware_safety_interlocks(mem_fraction=0.76)
    init_single_rank_nccl(seed=seed)

    bf16_ref_pt = os.path.join(exp7_cache_dir, "part_a_10k_bf16_baseline.json.ref.pt")
    ref_k = None
    ref_plog = None
    if os.path.exists(bf16_ref_pt):
        refs = torch.load(bf16_ref_pt, map_location="cpu", weights_only=True)
        ref_k = refs["caches"].get(eval_step)
        ref_plog = refs["prefix_logits"].get(eval_step)

    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, _ = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    model, _, _ = build_walloss_model(data)
    if use_hif4:
        patch_walloss_hif4(model, HiF4RecipeConfig.from_name(hif4_recipe))
    state = torch.load(ckpt_weights, map_location="cuda", weights_only=True)
    model.load_state_dict(state, strict=True)

    mk, _ = evaluate_walloss_crn(
        model, val_batches, data["tok"], pad_prefix=False, pad_action=False, ref_cache=ref_k, ode_batches=4
    )
    pm, _ = _eval_prefix_lm_probe(
        model, val_batches, data["tok"], pad_prefix=False, pad_action=False, bf16_ref_logits=ref_plog, kl_batches=4
    )
    res = {"ckpt_weights": ckpt_weights, "use_hif4": use_hif4, "hif4_recipe": hif4_recipe, "eval_step": eval_step, **mk, **pm}
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Aligned 10k HiFloat4 comparison & open-loop action evaluator")
    ap.add_argument("--hif4-json", type=str, default=DEFAULT_HIF4_10K_JSON)
    ap.add_argument("--exp7-cache-dir", type=str, default=DEFAULT_EXP7_CACHE_DIR)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--ckpt-weights", type=str, default=None, help="Optional: run live GPU CRN+ODE eval on saved .pt weights")
    ap.add_argument("--hif4", action="store_true")
    ap.add_argument("--hif4-recipe", type=str, default="all_linear")
    ap.add_argument("--eval-step", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    if args.ckpt_weights:
        evaluate_checkpoint_open_loop(
            args.ckpt_weights,
            use_hif4=args.hif4,
            hif4_recipe=args.hif4_recipe,
            eval_step=args.eval_step,
            seed=args.seed,
            exp7_cache_dir=args.exp7_cache_dir,
            out_json=args.output,
        )
    else:
        out_paths = [args.output] if args.output else None
        build_10k_comparison(
            hif4_json_path=args.hif4_json,
            exp7_cache_dir=args.exp7_cache_dir,
            out_paths=out_paths,
        )


if __name__ == "__main__":
    main()
