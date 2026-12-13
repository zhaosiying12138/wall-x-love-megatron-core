"""Orchestrator runner for RTX 5090 NVFP4 VLA training experiments.

Records environment manifest + hardware parity & SR unbiasedness self-checks
to results/nvfp4/env_manifest.json, and executes exp1..exp5 (plus optional exp6)
sequentially in isolated subprocesses to guarantee clean GPU memory & TE quantizer state.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch

from nvfp4.nvfp4_quant import run_nvfp4_self_checks

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", os.path.join(ROOT_DIR, "results", "nvfp4"))
MANIFEST_PATH = os.path.join(RESULTS_DIR, "env_manifest.json")

STAGES = [
    ("exp1", "nvfp4/exp1_layer_sensitivity.py", "exp1_layer_sensitivity.json"),
    ("exp2", "nvfp4/exp2_loss_gap_recipes.py", "exp2_loss_gap_recipes.json"),
    ("exp3", "nvfp4/exp3_spectral_correlation.py", "exp3_spectral_correlation.json"),
    ("exp4", "nvfp4/exp4_rotation_adamw_vs_muon.py", "exp4_rotation_adamw_vs_muon.json"),
    ("exp5", "nvfp4/exp5_gradient_zeroing_outliers.py", "exp5_gradient_zeroing_outliers.json"),
]


def collect_env_manifest(seed: int = 20261211) -> dict:
    import matplotlib
    import megatron.core
    import numpy
    import scipy
    import transformer_engine
    import transformer_engine.pytorch as te

    gpu_props = torch.cuda.get_device_properties(0)
    self_checks = run_nvfp4_self_checks(seed=seed)
    te_nvfp4_avail = te.is_nvfp4_available()

    manifest = {
        "seed": seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformer_engine_version": getattr(transformer_engine, "__version__", "2.21.0"),
        "megatron_core_version": getattr(megatron.core, "__version__", "0.20.1"),
        "numpy_version": numpy.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_mib": float(gpu_props.total_memory / (1024 ** 2)),
            "nvfp4_available": bool(te_nvfp4_avail[0] if isinstance(te_nvfp4_avail, tuple) else te_nvfp4_avail),
        },
        "nvfp4_self_checks": self_checks,
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--include-exp6", action="store_true")
    parser.add_argument("--include-exp7", action="store_true")
    parser.add_argument("--include-exp8", action="store_true")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_all = time.time()

    manifest = collect_env_manifest(seed=args.seed)
    gc.collect()
    torch.cuda.empty_cache()

    stage_timings = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT_DIR}:{env.get('PYTHONPATH', '')}"
    env["WXLM_NVFP4_RESULTS"] = RESULTS_DIR

    stages = list(STAGES)
    if args.include_exp6:
        stages.append(("exp6", "nvfp4/exp6_long_horizon_training.py", "exp6_long_horizon_training.json"))
    if args.include_exp7:
        stages.append(("exp7", "nvfp4/exp7_10k_long_horizon.py", "exp7_10k_long_horizon.json"))
    if args.include_exp8:
        stages.append(("exp8", "nvfp4/exp8_nvfp4_performance_vs_bf16.py", "exp8_nvfp4_performance_vs_bf16.json"))

    for tag, script_rel, out_name in stages:
        out_path = os.path.join(RESULTS_DIR, out_name)
        if args.skip_existing and os.path.exists(out_path):
            print(f"[run_all] Skipping {tag} (already exists: {out_path})", flush=True)
            stage_timings[tag] = {"skipped": True}
            continue
        t_s = time.time()
        print(f"[run_all] Launching {tag}: {script_rel}", flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT_DIR, script_rel)], cwd=ROOT_DIR, env=env, check=True)
        dt = time.time() - t_s
        rel_out = os.path.relpath(out_path, ROOT_DIR)
        stage_timings[tag] = {"elapsed_sec": float(dt), "output": rel_out}
        print(f"[run_all] Completed {tag} in {dt:.1f}s", flush=True)

    manifest["stage_timings"] = stage_timings
    manifest["total_elapsed_sec"] = float(time.time() - t_all)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[run_all] Saved {MANIFEST_PATH} (total {manifest['total_elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
