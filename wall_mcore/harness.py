"""Measurement protocol of the benchmark CLI (wall_mcore.bench).

Per run:  warmup steps  ->  Phase A: per-step wall time (sync each optimizer step)  ->  Phase B: back-to-back
steps with one final sync (sustained throughput)  ->  torch.profiler over a few steps (kernel launches,
kernel time, top kernels)  ->  peak memory  ->  nvidia-smi telemetry sampled throughout.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Callable, Dict, Optional

import torch


# ----------------------------------------------------------------------------- telemetry
class GpuTelemetry:
    """Background nvidia-smi sampler (clocks / power / temperature / utilisation)."""

    def __init__(self, interval: float = 0.25):
        self.interval, self.samples, self._stop = interval, [], threading.Event()
        self._t = None

    def _loop(self):
        q = "clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used"
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                sm, mem, pw, tp, ut, mu = [float(x) for x in out.split(",")]
                self.samples.append({"t": time.time(), "sm_mhz": sm, "mem_mhz": mem, "power_w": pw,
                                     "temp_c": tp, "util_pct": ut, "mem_used_mib": mu})
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True); self._t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self._t.join(timeout=5)

    def summary(self, t0: float, t1: float) -> Dict:
        s = [x for x in self.samples if t0 <= x["t"] <= t1]
        if not s:
            return {}
        agg = lambda k: {"mean": sum(x[k] for x in s) / len(s), "min": min(x[k] for x in s), "max": max(x[k] for x in s)}  # noqa: E731
        return {"n": len(s), "sm_mhz": agg("sm_mhz"), "power_w": agg("power_w"), "temp_c": agg("temp_c"),
                "util_pct": agg("util_pct"), "mem_used_mib": agg("mem_used_mib")}


# ----------------------------------------------------------------------------- statistics
def stats(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return {}
    return {"n": n, "mean": sum(xs) / n, "median": xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]),
            "min": xs[0], "max": xs[-1], "p05": xs[int(0.05 * (n - 1))], "p95": xs[int(0.95 * (n - 1))]}


# ----------------------------------------------------------------------------- profiler
_KERNEL_CATS = [
    ("nccl", ("nccl",)), ("gemm", ("gemm", "cutlass", "nvjet", "cublas", "s16816", "wgmma", "matmul")),
    ("attention", ("flash", "fmha", "fMHA", "attention", "cudnn_generated", "fused_attn", "mha")),
    ("elementwise", ("elementwise", "vectorized_elementwise", "unrolled_elementwise", "reduce_kernel", "CatArrayBatched",
                     "index", "copy_", "fill_", "triton_", "silu", "softmax", "norm", "rope", "rotary")),
    ("memcpy", ("memcpy", "Memset", "memset")),
]


def categorize(name: str) -> str:
    n = name.lower()
    for cat, keys in _KERNEL_CATS:
        if any(k.lower() in n for k in keys):
            return cat
    return "other"


def profile_steps(step_fn: Callable, n_steps: int, trace_path: Optional[str] = None, topk: int = 25):
    from torch.profiler import ProfilerActivity, profile
    step_fn()  # make sure everything is warm
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n_steps):
            step_fn()
        torch.cuda.synchronize()
    if trace_path:
        prof.export_chrome_trace(trace_path)
    ka = prof.key_averages()
    # CUDA device-type entries that are real kernels: user annotations (e.g. "Optimizer.step#FusedAdam.step")
    # also carry device_type CUDA but only aggregate their children (self device time == 0).  Kernel names may
    # themselves contain '#' (lambdas), so the filter is on self device time, not on the name.
    def dev_us(e):
        return float(getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0) or 0.0)

    kernels = [e for e in ka if e.device_type == torch.autograd.DeviceType.CUDA and (dev_us(e) > 0 or "#" not in e.key)]
    launches = sum(e.count for e in kernels)
    cuda_us = sum(dev_us(e) for e in kernels)
    by_cat: Dict[str, Dict] = {}
    for e in kernels:
        c = categorize(e.key)
        d = by_cat.setdefault(c, {"count": 0, "time_us": 0.0})
        d["count"] += e.count
        d["time_us"] += dev_us(e)
    for d in by_cat.values():                    # time_us stays the total over the profiled steps (legacy key)
        d["time_us_per_step"] = d["time_us"] / n_steps
    launch_cpu = sum(e.self_cpu_time_total for e in ka if "LaunchKernel" in e.key) / n_steps
    top = sorted(kernels, key=lambda e: -dev_us(e))[:topk]
    return {
        "steps": n_steps,
        "kernel_launches_per_step": launches / n_steps,
        "kernel_time_ms_per_step": cuda_us / 1e3 / n_steps,      # sum of kernel durations (streams may overlap)
        "launch_cpu_ms_per_step": launch_cpu / 1e3,
        "by_category": by_cat,
        "top_kernels": [{"name": e.key[:120], "count_per_step": e.count / n_steps,
                         "time_ms_per_step": dev_us(e) / 1e3 / n_steps} for e in top],
        "host_memcpys_per_step": sum(e.count for e in ka if "Memcpy" in e.key or "memcpy" in e.key) / n_steps,
    }


# ----------------------------------------------------------------------------- main protocol
def measure(step_fn: Callable, *, warmup: int, steps: int, prof_steps: int = 3, trace_path: Optional[str] = None,
            label: str = "") -> Dict:
    mem = lambda: {"peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}  # noqa: E731
    out: Dict = {"label": label}
    with GpuTelemetry() as tel:
        t_start = time.time()
        for _ in range(warmup):
            step_fn()
        torch.cuda.synchronize()
        out["mem_after_warmup"] = mem()
        # Phase A: per-step wall time
        torch.cuda.reset_peak_memory_stats()
        ta = []
        for _ in range(steps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            step_fn()
            torch.cuda.synchronize(); ta.append(time.perf_counter() - t0)
        out["mem_peak_phaseA"] = mem()
        # Phase B: back-to-back
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(steps):
            step_fn()
        torch.cuda.synchronize(); tb = time.perf_counter() - t0
        out["mem_peak_phaseB"] = mem()
        t_end = time.time()
    out["telemetry"] = tel.summary(t_start, t_end)
    out["phaseA_step_s"] = stats(ta)
    out["phaseA_step_s_list"] = ta
    out["phaseB_total_s"] = tb
    out["phaseB_step_s"] = tb / steps
    # profiler (outside telemetry window)
    out["profile"] = profile_steps(step_fn, prof_steps, trace_path)
    return out


def dump(result: Dict, path: str):
    """Write a result dict as JSON (tuples / tensors / numpy scalars fall back to float)."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=1, default=float)
    print(f"[harness] wrote {path}")
