"""Benchmark CLI behind the paper's step-time numbers.

    torchrun --standalone --nproc_per_node=1 -m wall_mcore.bench --tag mce_B4 --micro-batch-size 4 --global-batch-size 4
    torchrun --standalone --nproc_per_node=1 -m wall_mcore.bench --tag mcg_B4 --micro-batch-size 4 --global-batch-size 4 --cuda-graph manual
    torchrun --standalone --nproc_per_node=1 -m wall_mcore.bench --tag mce_tr_s10222 --micro-batch-size 4 \
        --global-batch-size 16 --warmup 0 --steps 0 --train-steps 400 --seed 10222

Per run: an optional loss-vs-wall-clock training run of --train-steps steps ('train'), then the measurement
protocol of harness.py ('bench': per-step and sustained step time, profiler, peak memory, GPU telemetry).
Everything is written to results/<tag>.json (result tags follow the paper: mce = eager, mcg = manual graph,
mcf = full graph, mc_muon = Muon, ...).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from . import harness
from .arguments import REPO_ROOT, add_bench_args, parse_args
from .training import Trainer


def main():
    args = parse_args(add_bench_args(argparse.ArgumentParser(prog="python -m wall_mcore.bench")))
    rank = int(os.environ.get("RANK", "0"))
    t_build = time.time()
    trainer = Trainer(args, metrics=not args.no_metrics)
    res = {"tag": args.tag, "rank": rank, "world_size": int(os.environ.get("WORLD_SIZE", "1")),
           "gpu": torch.cuda.get_device_name(0), "build_s": time.time() - t_build, "info": trainer.info,
           "args": vars(args), "torch": torch.__version__}
    ga = trainer.num_microbatches
    if args.train_steps > 0:
        rows, t0 = [], time.time()
        for i in range(args.train_steps):
            tl = time.perf_counter()
            loss = trainer.step()
            rows.append({"step": i + 1, "loss": loss, "t": time.time() - t0, "step_s": time.perf_counter() - tl})
            if rank == 0 and (i + 1) % max(1, args.train_steps // 20) == 0:
                print(f"[{args.tag}] step {i+1}/{args.train_steps} loss {loss:.4f} t={rows[-1]['t']:.1f}s", flush=True)
        res["train"] = rows
    if args.steps > 0:
        try:
            res["bench"] = harness.measure(trainer.step, warmup=args.warmup, steps=args.steps,
                                           prof_steps=args.prof_steps, trace_path=args.trace, label=args.tag)
            res["work"] = dict(trainer.work)         # real tokens / pad fraction of the last step's first micro-batch
            res["stretch"] = list(trainer.stretch or [])
            b = res["bench"]
            if rank == 0:
                w, s = trainer.work, b["phaseA_step_s"]["median"]
                tel = b["telemetry"]
                print(f"[{args.tag}] phaseA median {s*1e3:.1f} ms/step (min {b['phaseA_step_s']['min']*1e3:.1f}) | "
                      f"phaseB {b['phaseB_step_s']*1e3:.1f} ms/step | {w['samples']*ga/s:.2f} samples/s | "
                      f"{w['text_tokens']*ga/s:.0f} LM tok/s | peak {b['mem_peak_phaseB']['peak_alloc_gib']:.2f} GiB | "
                      f"kernels/step {b['profile']['kernel_launches_per_step']:.0f} | "
                      f"sm {tel.get('sm_mhz', {}).get('mean', 0):.0f} MHz {tel.get('power_w', {}).get('mean', 0):.0f} W "
                      f"{tel.get('temp_c', {}).get('max', 0):.0f}C", flush=True)
        except torch.cuda.OutOfMemoryError as e:
            res["bench"] = {"error": "OOM", "msg": str(e)[:200]}
            if rank == 0:
                print(f"[{args.tag}] OOM", flush=True)
    if rank == 0:
        harness.dump(res, args.out or os.path.join(REPO_ROOT, "results", f"{args.tag}.json"))


if __name__ == "__main__":
    main()
