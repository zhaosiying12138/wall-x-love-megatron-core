"""Standalone SM120 Microbenchmark Harness for `hif4_ops` vs. PyTorch BF16 and TE NVFP4.

Benchmarks:
  1. GEMM (`Y`, `dX`, `dW` individual + 3-GEMM sum + end-to-end `HiF4Linear` fwd+bwd including
     dynamic quantization) across representative `WallOssMcore` VLA shapes and compute-bound
     squares (`4096^3`, `8192^3`), comparing:
       - `hif4_ops` Path A (`s4_karatsuba`)
       - `hif4_ops` Path B (`bf16_tc`)
       - `hif4_ops` (`auto`)
       - PyTorch BF16 (`F.linear` / `nn.Linear`)
       - TransformerEngine `NVFP4BlockScaling` (where `M, N, K` are pad32-compatible)
     Reports median latency (ms), effective TFLOPS (`2*M*N*K/t` or `6*M*N*K/t`), speedup vs. BF16,
     and peak VRAM delta (MiB).
  2. Quantization (`1D`, `transpose+quant`, `dequant`, `RHT+quant`) and Fused Ops
     (`RMSNorm+HiF4`, `LayerNorm+HiF4`, `SiLU+HiF4`, `SwiGLU+HiF4`, `GELU+HiF4`) vs. unfused
     BF16 op + separate `hif4_quantize`. Reports median latency (ms), effective HBM bandwidth
     (GB/s), peak VRAM delta (MiB), and peak memory reduction (MiB).

Hardware Safety Interlocks (RTX 5090 Laptop 24 GB / SM120):
  - `torch.cuda.set_per_process_memory_fraction(0.76, device=0)`
  - Zero spin-warmup loops (fixed brief kernel warmup + CUDA event timing)
  - `nvidia-smi` thermal check pausing 5s if GPU temperature >= 75 C

Default output JSON:
  `/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif4_op_bench.json`
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    try:
        torch.cuda.set_per_process_memory_fraction(0.76, device=0)
    except Exception:
        pass

import hif4_ops
from hif4_ops import (
    HiF4Config,
    HiF4Linear,
    hif4_dequantize,
    hif4_gelu_quant,
    hif4_layernorm_quant,
    hif4_linear,
    hif4_quantize,
    hif4_rmsnorm_quant,
    hif4_silu_quant,
    hif4_swiglu_quant,
)

DEFAULT_OUT = "/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif4_op_bench.json"

GEMM_SHAPES: List[Tuple[str, int, int, int]] = [
    ("action_fc1", 40, 1024, 4096),
    ("merger_fc1", 648, 5120, 5120),
    ("merger_fc2", 648, 5120, 2048),
    ("lm_qkv", 968, 2048, 2560),
    ("lm_o_proj", 968, 2048, 2048),
    ("lm_fc1", 968, 2048, 22016),
    ("lm_fc2", 968, 11008, 2048),
    ("vit_qkv", 2592, 1280, 3840),
    ("vit_fc1", 2592, 1280, 6912),
    ("vit_fc2", 2592, 3456, 1280),
    ("square_4096", 4096, 4096, 4096),
    ("square_8192", 8192, 8192, 8192),
]

FUSED_SHAPES: List[Tuple[str, int, int]] = [
    ("action_1024", 40, 1024),
    ("merger_5120", 648, 5120),
    ("lm_hidden_2048", 968, 2048),
    ("lm_mlp_11008", 968, 11008),
    ("vit_hidden_1280", 2592, 1280),
    ("square_4096", 4096, 4096),
]

COMPOUND_BENCH_CASES: List[Tuple[str, str, int, int, int]] = [
    # (case_name, op_kind, M, K, N)
    ("rmsnorm_lm_qkv", "rmsnorm_linear", 968, 2048, 2560),
    ("rmsnorm_lm_o_proj", "rmsnorm_linear", 968, 2048, 2048),
    ("rmsnorm_vit_qkv", "rmsnorm_linear", 2592, 1280, 3840),
    ("rmsnorm_merger_fc1", "rmsnorm_linear", 648, 5120, 5120),
    ("rmsnorm_square_4096", "rmsnorm_linear", 4096, 4096, 4096),
    ("swiglu_lm_fc2", "swiglu_linear", 968, 11008, 2048),
    ("swiglu_square_4096", "swiglu_linear", 4096, 4096, 4096),
    ("gelu_vit_fc2", "gelu_linear", 2592, 3456, 1280),
    ("gelu_merger_fc2", "gelu_linear", 648, 5120, 2048),
    ("linear_gelu_vit_fc1", "linear_gelu", 2592, 1280, 6912),
    ("linear_silu_lm_qkv", "linear_silu", 968, 2048, 2560),
    ("linear_silu_lm_fc1", "linear_silu", 968, 2048, 22016),
]


# ---------------------------------------------------------------------------
# Hardware Safety & Timing Utilities
# ---------------------------------------------------------------------------

def check_thermal_safe(max_temp_c: float = 75.0) -> Dict[str, float]:
    """Poll `nvidia-smi` and pause 5s if GPU temperature >= max_temp_c."""
    try:
        def _query() -> Dict[str, float]:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,power.draw,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            parts = [float(x.strip()) for x in out.splitlines()[0].split(",")]
            return {"temp_c": parts[0], "power_w": parts[1], "mem_mib": parts[2]}

        info = _query()
        while info["temp_c"] >= max_temp_c:
            print(
                f"[bench_hif4_ops][ThermalGuard] GPU {info['temp_c']:.0f}C >= {max_temp_c:.0f}C; cooling 5s...",
                flush=True,
            )
            time.sleep(5.0)
            info = _query()
        return info
    except Exception:
        return {"temp_c": 0.0, "power_w": 0.0, "mem_mib": 0.0}


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bench_cuda_fn(
    fn: Callable[[], Any],
    warmup: int = 8,
    iters: int = 30,
) -> Dict[str, float]:
    """Time a CUDA callable using CUDA events and measure peak VRAM delta (MiB)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = [starts[i].elapsed_time(ends[i]) for i in range(iters)]
    peak_alloc = torch.cuda.max_memory_allocated()
    delta_mib = max(0.0, float(peak_alloc - base_alloc) / (1024.0 ** 2))
    return {
        "median_ms": round(float(st.median(times_ms)), 4),
        "min_ms": round(float(min(times_ms)), 4),
        "peak_vram_delta_mib": round(delta_mib, 3),
    }


# ---------------------------------------------------------------------------
# API Signature Adapters
# ---------------------------------------------------------------------------

def _make_config(gemm_backend: str) -> HiF4Config:
    sig = inspect.signature(HiF4Config)
    kw: Dict[str, Any] = {}
    for bk in ("gemm_mode", "gemm_backend", "backend", "gemm_path", "path", "kernel"):
        if bk in sig.parameters:
            kw[bk] = gemm_backend
            break
    return HiF4Config(**kw)


def _call_hif4_linear(x: torch.Tensor, w: torch.Tensor, backend: str) -> torch.Tensor:
    sig = inspect.signature(hif4_linear)
    kw: Dict[str, Any] = {}
    if "bias" in sig.parameters:
        kw["bias"] = None
    cfg = _make_config(backend)
    for ck in ("config", "cfg"):
        if ck in sig.parameters:
            kw[ck] = cfg
            break
    for bk in ("gemm_backend", "backend", "gemm_path", "path"):
        if bk in sig.parameters:
            kw[bk] = backend
            break
    return hif4_linear(x, w, **kw)


def _call_dequantize(payload: torch.Tensor, meta: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    sig = inspect.signature(hif4_dequantize)
    kw: Dict[str, Any] = {}
    for ck in ("cols", "orig_cols", "k", "K", "out_cols"):
        if ck in sig.parameters:
            kw[ck] = cols
            break
    for dk in ("dtype", "out_dtype"):
        if dk in sig.parameters:
            kw[dk] = dtype
            break
    return hif4_dequantize(payload, meta, **kw)


def _unpack_q(res: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(res, "payload") and hasattr(res, "meta"):
        return res.payload, res.meta
    if isinstance(res, (tuple, list)) and len(res) >= 2:
        return res[0], res[1]
    raise TypeError(f"Unexpected quantize return type: {type(res)}")


def _make_hadamard_64(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / 8.0).to(device=device, dtype=dtype).contiguous()


# ---------------------------------------------------------------------------
# Benchmark 1: GEMM (`Y`, `dX`, `dW`, 3-GEMM, and End-to-End `HiF4Linear`)
# ---------------------------------------------------------------------------

def _check_te_nvfp4() -> Tuple[bool, Optional[Any], Optional[Any], str]:
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import NVFP4BlockScaling

        avail = te.is_nvfp4_available()
        ok = bool(avail[0] if isinstance(avail, tuple) else avail)
        if not ok:
            return False, None, None, "te.is_nvfp4_available() == False"
        return True, te, NVFP4BlockScaling, "ok"
    except Exception as exc:
        return False, None, None, str(exc)


def benchmark_gemms(
    shapes: List[Tuple[str, int, int, int]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    te_ok, te_mod, te_recipe_cls, te_reason = _check_te_nvfp4()
    results: Dict[str, Any] = {}

    for name, M, K, N in shapes:
        check_thermal_safe(75.0)
        # Use slightly fewer iterations for 8192^3 to avoid excessive thermal ramp
        shape_iters = min(iters, 20) if max(M, N, K) >= 8192 else iters
        shape_warmup = min(warmup, 5) if max(M, N, K) >= 8192 else warmup

        flops_single = 2.0 * M * N * K
        flops_3gemm = 6.0 * M * N * K
        shape_entry: Dict[str, Any] = {
            "M": M,
            "K": K,
            "N": N,
            "pad32_compatible": (M % 32 == 0 and N % 32 == 0 and K % 32 == 0),
        }

        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
        dy = torch.randn((M, N), device=dev, dtype=torch.bfloat16) / math.sqrt(N)
        w_t = w.t().contiguous()
        dy_t = dy.t().contiguous()
        x_t = x.t().contiguous()

        def _add_tflops(rec: Dict[str, float], flops: float) -> Dict[str, float]:
            rec["effective_tflops"] = round(flops / (rec["median_ms"] * 1e-3) / 1e12, 3)
            return rec

        # 1) PyTorch BF16 baseline (3 individual GEMMs + nn.Linear fwd+bwd)
        with torch.no_grad():
            bf_y = _add_tflops(_bench_cuda_fn(lambda: F.linear(x, w), shape_warmup, shape_iters), flops_single)
            bf_dx = _add_tflops(_bench_cuda_fn(lambda: F.linear(dy, w_t), shape_warmup, shape_iters), flops_single)
            bf_dw = _add_tflops(_bench_cuda_fn(lambda: F.linear(dy_t, x_t), shape_warmup, shape_iters), flops_single)

        bf_3gemm_ms = bf_y["median_ms"] + bf_dx["median_ms"] + bf_dw["median_ms"]
        bf_3gemm_tflops = flops_3gemm / (bf_3gemm_ms * 1e-3) / 1e12

        lin_bf16 = nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
        x_req = x.clone().requires_grad_(True)

        def _e2e_bf16() -> None:
            lin_bf16.zero_grad(set_to_none=True)
            x_req.grad = None
            out = lin_bf16(x_req)
            out.backward(dy)

        bf_e2e = _add_tflops(_bench_cuda_fn(_e2e_bf16, shape_warmup, shape_iters), flops_3gemm)
        bf_e2e["speedup_vs_bf16"] = 1.0

        shape_entry["bf16"] = {
            "Y": bf_y,
            "dX": bf_dx,
            "dW": bf_dw,
            "3gemm_sum": {
                "median_ms": round(bf_3gemm_ms, 4),
                "effective_tflops": round(bf_3gemm_tflops, 3),
                "peak_vram_delta_mib": round(max(bf_y["peak_vram_delta_mib"], bf_dx["peak_vram_delta_mib"], bf_dw["peak_vram_delta_mib"]), 3),
                "speedup_vs_bf16": 1.0,
            },
            "e2e_fwd_bwd": bf_e2e,
        }
        del lin_bf16, x_req
        _cleanup_cuda()

        # 2) hif4_ops: Path A (s4_karatsuba), Path B (bf16_tc), and auto
        for backend in ("s4_karatsuba", "bf16_tc", "auto"):
            key = f"hif4_{backend}"
            try:
                with torch.no_grad():
                    r_y = _add_tflops(
                        _bench_cuda_fn(lambda: _call_hif4_linear(x, w, backend=backend), shape_warmup, shape_iters),
                        flops_single,
                    )
                    r_y["speedup_vs_bf16"] = round(bf_y["median_ms"] / r_y["median_ms"], 3)

                    r_dx = _add_tflops(
                        _bench_cuda_fn(lambda: _call_hif4_linear(dy, w_t, backend=backend), shape_warmup, shape_iters),
                        flops_single,
                    )
                    r_dx["speedup_vs_bf16"] = round(bf_dx["median_ms"] / r_dx["median_ms"], 3)

                    r_dw = _add_tflops(
                        _bench_cuda_fn(lambda: _call_hif4_linear(dy_t, x_t, backend=backend), shape_warmup, shape_iters),
                        flops_single,
                    )
                    r_dw["speedup_vs_bf16"] = round(bf_dw["median_ms"] / r_dw["median_ms"], 3)

                sum_ms = r_y["median_ms"] + r_dx["median_ms"] + r_dw["median_ms"]
                sum_tflops = flops_3gemm / (sum_ms * 1e-3) / 1e12

                # End-to-end HiF4Linear fwd+bwd (includes dynamic quantization + autograd)
                mod_hif4 = HiF4Linear(K, N, bias=False, config=_make_config(backend)).to(device=dev, dtype=torch.bfloat16)
                xh = x.clone().requires_grad_(True)

                def _e2e_hif4() -> None:
                    mod_hif4.zero_grad(set_to_none=True)
                    xh.grad = None
                    out = mod_hif4(xh)
                    out.backward(dy)

                r_e2e = _add_tflops(_bench_cuda_fn(_e2e_hif4, shape_warmup, shape_iters), flops_3gemm)
                r_e2e["speedup_vs_bf16"] = round(bf_e2e["median_ms"] / r_e2e["median_ms"], 3)

                shape_entry[key] = {
                    "Y": r_y,
                    "dX": r_dx,
                    "dW": r_dw,
                    "3gemm_sum": {
                        "median_ms": round(sum_ms, 4),
                        "effective_tflops": round(sum_tflops, 3),
                        "peak_vram_delta_mib": round(
                            max(r_y["peak_vram_delta_mib"], r_dx["peak_vram_delta_mib"], r_dw["peak_vram_delta_mib"]),
                            3,
                        ),
                        "speedup_vs_bf16": round(bf_3gemm_ms / sum_ms, 3),
                    },
                    "e2e_fwd_bwd": r_e2e,
                }
                del mod_hif4, xh
                _cleanup_cuda()
            except Exception as exc:
                shape_entry[key] = {"available": False, "error": str(exc)}
                _cleanup_cuda()

        # 3) TransformerEngine NVFP4BlockScaling (when M, N, K are pad32-compatible)
        if not te_ok:
            shape_entry["te_nvfp4"] = {"available": False, "reason": te_reason}
        elif not shape_entry["pad32_compatible"]:
            shape_entry["te_nvfp4"] = {
                "available": False,
                "reason": f"Shape ({M}, {K}, {N}) not pad32-compatible (M%32={M%32}, K%32={K%32}, N%32={N%32})",
            }
        else:
            try:
                nvfp4_recipe = te_recipe_cls(
                    disable_rht=True,
                    disable_stochastic_rounding=False,
                    disable_2d_quantization=False,
                )
                te_lin = te_mod.Linear(K, N, bias=False, params_dtype=torch.bfloat16).to(device=dev)
                xt = x.clone().requires_grad_(True)

                def _e2e_te_nocache() -> None:
                    te_lin.zero_grad(set_to_none=True)
                    xt.grad = None
                    with te_mod.autocast(enabled=True, recipe=nvfp4_recipe):
                        out = te_lin(xt, is_first_microbatch=None)
                    out.backward(dy)

                def _e2e_te_wcache() -> None:
                    te_lin.zero_grad(set_to_none=True)
                    xt.grad = None
                    with te_mod.autocast(enabled=True, recipe=nvfp4_recipe):
                        out = te_lin(xt, is_first_microbatch=False)
                    out.backward(dy)

                # Prime weight cache once
                with te_mod.autocast(enabled=True, recipe=nvfp4_recipe):
                    te_lin(xt, is_first_microbatch=True).backward(dy)

                te_nc = _add_tflops(_bench_cuda_fn(_e2e_te_nocache, shape_warmup, shape_iters), flops_3gemm)
                te_nc["speedup_vs_bf16"] = round(bf_e2e["median_ms"] / te_nc["median_ms"], 3)
                te_wc = _add_tflops(_bench_cuda_fn(_e2e_te_wcache, shape_warmup, shape_iters), flops_3gemm)
                te_wc["speedup_vs_bf16"] = round(bf_e2e["median_ms"] / te_wc["median_ms"], 3)

                shape_entry["te_nvfp4"] = {
                    "available": True,
                    "e2e_fwd_bwd_nocache": te_nc,
                    "e2e_fwd_bwd_wcache": te_wc,
                }
                del te_lin, xt
                _cleanup_cuda()
            except Exception as exc:
                shape_entry["te_nvfp4"] = {"available": False, "error": str(exc)}
                _cleanup_cuda()

        del x, w, dy, w_t, dy_t, x_t
        _cleanup_cuda()
        results[name] = shape_entry
        print(
            f"[bench_hif4_ops][GEMM] {name} ({M},{K},{N}): "
            f"BF16 e2e={shape_entry['bf16']['e2e_fwd_bwd']['median_ms']:.3f}ms "
            f"({shape_entry['bf16']['e2e_fwd_bwd']['effective_tflops']:.1f} TF/s)",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Quantization & Fused Norm/Activation Ops
# ---------------------------------------------------------------------------

def _measure_bw_entry(
    fn: Callable[[], Any],
    bytes_moved: float,
    warmup: int,
    iters: int,
) -> Dict[str, float]:
    res = _bench_cuda_fn(fn, warmup=warmup, iters=iters)
    res["effective_bandwidth_gbps"] = round(bytes_moved / (res["median_ms"] * 1e-3) / 1e9, 2)
    return res


def benchmark_quant_and_fused(
    shapes: List[Tuple[str, int, int]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    h64 = _make_hadamard_64(dev, torch.bfloat16)
    quant_transpose_fn = getattr(hif4_ops, "hif4_quantize_transpose", None)

    results: Dict[str, Any] = {}

    for name, M, K in shapes:
        check_thermal_safe(75.0)
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        x2 = torch.randn((M, 2 * K), device=dev, dtype=torch.bfloat16)
        w = torch.randn((K,), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
        b = torch.randn((K,), device=dev, dtype=torch.bfloat16) * 0.1

        k_blocks = (K + 63) // 64
        m_blocks = (M + 63) // 64
        # Exact logical HBM bytes: BF16 input/output (2 B/elem), HiF4 payload (32 B/blk) + meta (4 B/blk) = 36 B/blk
        bf16_bytes = float(M * K * 2)
        hif4_bytes = float(M * k_blocks * 36)
        hif4_t_bytes = float(K * m_blocks * 36)

        p0, m0 = _unpack_q(hif4_quantize(x))

        # --- Quantization primitives ---
        q1d = _measure_bw_entry(lambda: hif4_quantize(x), bf16_bytes + hif4_bytes, warmup, iters)
        dq = _measure_bw_entry(lambda: _call_dequantize(p0, m0, cols=K, dtype=torch.bfloat16), hif4_bytes + bf16_bytes, warmup, iters)

        if quant_transpose_fn is not None:
            qt = _measure_bw_entry(lambda: quant_transpose_fn(x), bf16_bytes + hif4_t_bytes, warmup, iters)
            qt["fused_transpose"] = True
        else:
            qt = _measure_bw_entry(lambda: hif4_quantize(x.t().contiguous()), bf16_bytes + hif4_t_bytes, warmup, iters)
            qt["fused_transpose"] = False

        def _rht_quant() -> Any:
            if K % 64 == 0:
                xr = (x.reshape(-1, 64) @ h64).reshape(M, K)
            else:
                pad_k = k_blocks * 64
                xp = F.pad(x, (0, pad_k - K))
                xr = (xp.reshape(-1, 64) @ h64).reshape(M, pad_k)[:, :K]
            return hif4_quantize(xr)

        rht_q = _measure_bw_entry(_rht_quant, bf16_bytes + hif4_bytes, warmup, iters)
        rht_fused_fn = (
            getattr(hif4_ops, "hif4_fused_rht_quant", None)
            or getattr(hif4_ops, "hif4_rht_quantize", None)
            or getattr(hif4_ops, "hif4_rht_quant", None)
        )
        if rht_fused_fn is not None:
            rht_q_fused = _measure_bw_entry(lambda: rht_fused_fn(x), bf16_bytes + hif4_bytes, warmup, iters)
            rht_q_fused["speedup_vs_unfused"] = round(rht_q["median_ms"] / rht_q_fused["median_ms"], 3)
            rht_q_fused["peak_memory_reduction_mib"] = round(
                rht_q["peak_vram_delta_mib"] - rht_q_fused["peak_vram_delta_mib"], 3
            )
        else:
            rht_q_fused = None

        # --- Fused vs Unfused Ops ---
        # 1) RMSNorm + HiF4
        fused_rms = _measure_bw_entry(lambda: hif4_rmsnorm_quant(x, w, 1e-6), bf16_bytes + K * 2.0 + hif4_bytes, warmup, iters)

        def _unfused_rms() -> Any:
            xf = x.float()
            y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
            return hif4_quantize(y)

        unfused_rms = _measure_bw_entry(_unfused_rms, bf16_bytes + K * 2.0 + hif4_bytes, warmup, iters)

        # 2) LayerNorm + HiF4
        fused_ln = _measure_bw_entry(lambda: hif4_layernorm_quant(x, w, b, 1e-5), bf16_bytes + K * 4.0 + hif4_bytes, warmup, iters)

        def _unfused_ln() -> Any:
            y = F.layer_norm(x, (K,), w, b, 1e-5)
            return hif4_quantize(y)

        unfused_ln = _measure_bw_entry(_unfused_ln, bf16_bytes + K * 4.0 + hif4_bytes, warmup, iters)

        # 3) SiLU + HiF4
        fused_silu = _measure_bw_entry(lambda: hif4_silu_quant(x), bf16_bytes + hif4_bytes, warmup, iters)
        unfused_silu = _measure_bw_entry(lambda: hif4_quantize(F.silu(x)), bf16_bytes + hif4_bytes, warmup, iters)

        # 4) SwiGLU + HiF4 (reads 2*M*K BF16, writes M*k_blocks*36 HiF4)
        fused_swiglu = _measure_bw_entry(lambda: hif4_swiglu_quant(x2), 2.0 * bf16_bytes + hif4_bytes, warmup, iters)

        def _unfused_swiglu() -> Any:
            g, u = x2.chunk(2, dim=-1)
            return hif4_quantize(F.silu(g) * u)

        unfused_swiglu = _measure_bw_entry(_unfused_swiglu, 2.0 * bf16_bytes + hif4_bytes, warmup, iters)

        # 5) GELU + HiF4
        fused_gelu = _measure_bw_entry(lambda: hif4_gelu_quant(x), bf16_bytes + hif4_bytes, warmup, iters)
        unfused_gelu = _measure_bw_entry(lambda: hif4_quantize(F.gelu(x)), bf16_bytes + hif4_bytes, warmup, iters)

        def _pair(fused: Dict[str, float], unfused: Dict[str, float]) -> Dict[str, Any]:
            return {
                "fused": fused,
                "unfused": unfused,
                "speedup_vs_unfused": round(unfused["median_ms"] / fused["median_ms"], 3),
                "peak_memory_reduction_mib": round(unfused["peak_vram_delta_mib"] - fused["peak_vram_delta_mib"], 3),
            }

        results[name] = {
            "M": M,
            "K": K,
            "quantization": {
                "quantize_1d": q1d,
                "quantize_transpose": qt,
                "dequantize": dq,
                "rht_quantize": rht_q,
                "rht_quantize_fused": rht_q_fused,
            },
            "fused_ops": {
                "rmsnorm_hif4": _pair(fused_rms, unfused_rms),
                "layernorm_hif4": _pair(fused_ln, unfused_ln),
                "silu_hif4": _pair(fused_silu, unfused_silu),
                "swiglu_hif4": _pair(fused_swiglu, unfused_swiglu),
                "gelu_hif4": _pair(fused_gelu, unfused_gelu),
            },
        }
        del x, x2, w, b, p0, m0
        _cleanup_cuda()
        print(
            f"[bench_hif4_ops][Fused] {name} ({M},{K}): "
            f"SwiGLU speedup={results[name]['fused_ops']['swiglu_hif4']['speedup_vs_unfused']:.2f}x, "
            f"RMSNorm speedup={results[name]['fused_ops']['rmsnorm_hif4']['speedup_vs_unfused']:.2f}x",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Benchmark 3: Holistic Compound Operator Fusion (Norm/Act+HiF4+GEMM & GEMM+Act)
# ---------------------------------------------------------------------------

def _resolve_op(name: str) -> Any:
    nn_mod = getattr(hif4_ops, "nn", None)
    return getattr(hif4_ops, name, None) or (getattr(nn_mod, name, None) if nn_mod is not None else None)


def _find_packed_gemm_fn() -> Optional[Callable[..., torch.Tensor]]:
    for cand in ("hif4_gemm_packed", "hif4_packed_gemm", "hif4_gemm", "hif4_linear_quantized"):
        fn = getattr(hif4_ops, cand, None)
        if fn is not None:
            return fn
    return None


def _run_packed_gemm(
    packed_fn: Callable[..., torch.Tensor],
    a_p: torch.Tensor,
    a_m: torch.Tensor,
    b_p: torch.Tensor,
    b_m: torch.Tensor,
    M: int,
    N: int,
    K: int,
) -> torch.Tensor:
    sig = inspect.signature(packed_fn)
    n_params = len(sig.parameters)
    kw: Dict[str, Any] = {}
    for kk, val in (("M", M), ("N", N), ("K", K), ("k", K), ("cols", K)):
        if kk in sig.parameters:
            kw[kk] = val
    for dk in ("out_dtype", "dtype"):
        if dk in sig.parameters:
            kw[dk] = torch.bfloat16
    if len(kw) > 0 or n_params >= 4:
        return packed_fn(a_p, a_m, b_p, b_m, **kw)
    return packed_fn((a_p, a_m), (b_p, b_m), **kw)


def benchmark_compound_fusion(
    cases: List[Tuple[str, str, int, int, int]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Compare single-kernel fused compound ops vs 2-stage unfused, 3-stage naive, BF16, and TE NVFP4."""
    dev = torch.device("cuda:0")
    te_ok, te_mod, te_recipe_cls, te_reason = _check_te_nvfp4()
    packed_gemm_fn = _find_packed_gemm_fn()

    fn_rms_lin = _resolve_op("hif4_fused_rmsnorm_linear")
    fn_swiglu_lin = _resolve_op("hif4_fused_swiglu_linear")
    fn_gelu_lin = _resolve_op("hif4_fused_gelu_linear")
    fn_lin_act = _resolve_op("hif4_fused_linear_act")

    cls_rms_lin = _resolve_op("HiF4RMSNormLinear")
    cls_swiglu_lin = _resolve_op("HiF4SwiGLULinear")
    cls_gelu_lin = _resolve_op("HiF4GELULinear")

    results: Dict[str, Any] = {}

    for name, op_kind, M, K, N in cases:
        check_thermal_safe(75.0)
        flops_fwd = 2.0 * M * N * K
        flops_fb = 6.0 * M * N * K

        k_blocks = (K + 63) // 64
        n_blocks = (N + 63) // 64
        hif4_act_bytes = float(M * k_blocks * 36)
        bf16_act_bytes = float(M * K * 2)
        bf16_out_bytes = float(M * N * 2)

        # Analytical intermediate HBM traffic eliminated by single-kernel fusion:
        # 2-stage writes & re-reads intermediate HiF4 (or BF16 output for GEMM+Act);
        # 3-stage additionally writes & re-reads intermediate BF16 before quantizing.
        if op_kind in ("rmsnorm_linear", "swiglu_linear", "gelu_linear"):
            saved_vs_2stage_bytes = 2.0 * hif4_act_bytes
            saved_vs_3stage_bytes = 2.0 * bf16_act_bytes + 2.0 * hif4_act_bytes
            baseline_3stage_bytes = (
                (2.0 if op_kind == "swiglu_linear" else 1.0) * bf16_act_bytes
                + float(N * k_blocks * 36)
                + bf16_out_bytes
                + saved_vs_3stage_bytes
            )
        else:
            saved_vs_2stage_bytes = 2.0 * bf16_out_bytes
            saved_vs_3stage_bytes = 2.0 * bf16_out_bytes
            baseline_3stage_bytes = bf16_act_bytes + float(N * k_blocks * 36) + bf16_out_bytes + saved_vs_2stage_bytes

        x_in = torch.randn((M, 2 * K if op_kind == "swiglu_linear" else K), device=dev, dtype=torch.bfloat16) * 0.25
        norm_w = torch.randn((K,), device=dev, dtype=torch.bfloat16) * 0.25 + 1.0
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
        b = torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.05
        dy = torch.randn((M, N), device=dev, dtype=torch.bfloat16) / math.sqrt(N)

        w_p, w_m = _unpack_q(hif4_quantize(w))

        def _fmt_fwd(rec: Dict[str, float], bf_ms: float) -> Dict[str, Any]:
            rec["effective_tflops"] = round(flops_fwd / (rec["median_ms"] * 1e-3) / 1e12, 3)
            rec["speedup_vs_bf16"] = round(bf_ms / rec["median_ms"], 3)
            return rec

        def _fmt_fb(rec: Dict[str, float], bf_ms: float) -> Dict[str, Any]:
            rec["effective_tflops"] = round(flops_fb / (rec["median_ms"] * 1e-3) / 1e12, 3)
            rec["speedup_vs_bf16"] = round(bf_ms / rec["median_ms"], 3)
            return rec

        # 1) PyTorch BF16 baseline (fwd & fwd+bwd)
        with torch.no_grad():
            if op_kind == "rmsnorm_linear":
                def _bf16_fwd() -> torch.Tensor:
                    xf = x_in.float()
                    xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float()).to(torch.bfloat16)
                    return F.linear(xn, w, b)
            elif op_kind == "swiglu_linear":
                def _bf16_fwd() -> torch.Tensor:
                    g, u = x_in.chunk(2, dim=-1)
                    return F.linear(F.silu(g) * u, w, b)
            elif op_kind == "gelu_linear":
                def _bf16_fwd() -> torch.Tensor:
                    return F.linear(F.gelu(x_in), w, b)
            elif op_kind == "linear_gelu":
                def _bf16_fwd() -> torch.Tensor:
                    return F.gelu(F.linear(x_in, w, b))
            else:
                def _bf16_fwd() -> torch.Tensor:
                    return F.silu(F.linear(x_in, w, b))

            bf_fwd = _bench_cuda_fn(_bf16_fwd, warmup, iters)
            bf_fwd["effective_tflops"] = round(flops_fwd / (bf_fwd["median_ms"] * 1e-3) / 1e12, 3)
            bf_fwd["speedup_vs_bf16"] = 1.0

        xb = x_in.clone().requires_grad_(True)
        wb = w.clone().requires_grad_(True)
        bb = b.clone().requires_grad_(True)
        nwb = norm_w.clone().requires_grad_(True)

        def _bf16_fb() -> None:
            for t in (xb, wb, bb, nwb):
                t.grad = None
            if op_kind == "rmsnorm_linear":
                xf = xb.float()
                xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nwb.float()).to(torch.bfloat16)
                out = F.linear(xn, wb, bb)
            elif op_kind == "swiglu_linear":
                g, u = xb.chunk(2, dim=-1)
                out = F.linear(F.silu(g) * u, wb, bb)
            elif op_kind == "gelu_linear":
                out = F.linear(F.gelu(xb), wb, bb)
            elif op_kind == "linear_gelu":
                out = F.gelu(F.linear(xb, wb, bb))
            else:
                out = F.silu(F.linear(xb, wb, bb))
            out.backward(dy)

        bf_fb = _bench_cuda_fn(_bf16_fb, warmup, iters)
        bf_fb["effective_tflops"] = round(flops_fb / (bf_fb["median_ms"] * 1e-3) / 1e12, 3)
        bf_fb["speedup_vs_bf16"] = 1.0
        del xb, wb, bb, nwb
        _cleanup_cuda()

        # 2) 3-stage naive HiF4 (`PyTorch BF16 Norm/Act -> hif4_quantize -> HiF4 GEMM`)
        with torch.no_grad():
            if op_kind == "rmsnorm_linear":
                def _naive3_fwd() -> torch.Tensor:
                    xf = x_in.float()
                    xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float()).to(torch.bfloat16)
                    if packed_gemm_fn is not None:
                        ap, am = _unpack_q(hif4_quantize(xn))
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(xn, w, backend="auto") + b
            elif op_kind == "swiglu_linear":
                def _naive3_fwd() -> torch.Tensor:
                    g, u = x_in.chunk(2, dim=-1)
                    act = F.silu(g) * u
                    if packed_gemm_fn is not None:
                        ap, am = _unpack_q(hif4_quantize(act))
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(act, w, backend="auto") + b
            elif op_kind == "gelu_linear":
                def _naive3_fwd() -> torch.Tensor:
                    act = F.gelu(x_in)
                    if packed_gemm_fn is not None:
                        ap, am = _unpack_q(hif4_quantize(act))
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(act, w, backend="auto") + b
            elif op_kind == "linear_gelu":
                def _naive3_fwd() -> torch.Tensor:
                    return F.gelu(_call_hif4_linear(x_in, w, backend="auto") + b)
            else:
                def _naive3_fwd() -> torch.Tensor:
                    return F.silu(_call_hif4_linear(x_in, w, backend="auto") + b)

            naive3_fwd = _fmt_fwd(_bench_cuda_fn(_naive3_fwd, warmup, iters), bf_fwd["median_ms"])

        # 3) 2-stage unfused HiF4 (`Norm/Act+HiF4 -> HBM -> HiF4 GEMM`)
        with torch.no_grad():
            if op_kind == "rmsnorm_linear":
                def _unfused2_fwd() -> torch.Tensor:
                    ap, am = _unpack_q(hif4_rmsnorm_quant(x_in, norm_w, 1e-6))
                    if packed_gemm_fn is not None:
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(_call_dequantize(ap, am, K, torch.bfloat16), w, backend="auto") + b
            elif op_kind == "swiglu_linear":
                def _unfused2_fwd() -> torch.Tensor:
                    ap, am = _unpack_q(hif4_swiglu_quant(x_in))
                    if packed_gemm_fn is not None:
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(_call_dequantize(ap, am, K, torch.bfloat16), w, backend="auto") + b
            elif op_kind == "gelu_linear":
                def _unfused2_fwd() -> torch.Tensor:
                    ap, am = _unpack_q(hif4_gelu_quant(x_in))
                    if packed_gemm_fn is not None:
                        return _run_packed_gemm(packed_gemm_fn, ap, am, w_p, w_m, M, N, K) + b
                    return _call_hif4_linear(_call_dequantize(ap, am, K, torch.bfloat16), w, backend="auto") + b
            elif op_kind == "linear_gelu":
                def _unfused2_fwd() -> torch.Tensor:
                    return F.gelu(_call_hif4_linear(x_in, w, backend="auto") + b)
            else:
                def _unfused2_fwd() -> torch.Tensor:
                    return F.silu(_call_hif4_linear(x_in, w, backend="auto") + b)

            unfused2_fwd = _fmt_fwd(_bench_cuda_fn(_unfused2_fwd, warmup, iters), bf_fwd["median_ms"])
            unfused2_fwd["used_packed_gemm"] = (packed_gemm_fn is not None)

        # 2-stage unfused fwd+bwd (HiF4Linear + separate PyTorch/HiF4 norm/act)
        mod_lin_2 = HiF4Linear(K, N, bias=True, config=_make_config("auto")).to(device=dev, dtype=torch.bfloat16)
        x2_req = x_in.clone().requires_grad_(True)
        nw2_req = norm_w.clone().requires_grad_(True)

        def _unfused2_fb() -> None:
            mod_lin_2.zero_grad(set_to_none=True)
            x2_req.grad = None
            nw2_req.grad = None
            if op_kind == "rmsnorm_linear":
                xf = x2_req.float()
                xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw2_req.float()).to(torch.bfloat16)
                out = mod_lin_2(xn)
            elif op_kind == "swiglu_linear":
                g, u = x2_req.chunk(2, dim=-1)
                out = mod_lin_2(F.silu(g) * u)
            elif op_kind == "gelu_linear":
                out = mod_lin_2(F.gelu(x2_req))
            elif op_kind == "linear_gelu":
                out = F.gelu(mod_lin_2(x2_req))
            else:
                out = F.silu(mod_lin_2(x2_req))
            out.backward(dy)

        unfused2_fb = _fmt_fb(_bench_cuda_fn(_unfused2_fb, warmup, iters), bf_fb["median_ms"])
        del mod_lin_2, x2_req, nw2_req
        _cleanup_cuda()

        # 4) Holistic single-kernel fused compound op (fwd & fwd+bwd)
        fused_entry: Dict[str, Any] = {"available": False}
        try:
            fused_fwd_fn: Optional[Callable[[], torch.Tensor]] = None
            fused_fb_fn: Optional[Callable[[], None]] = None
            cleanup_objs: List[Any] = []

            if op_kind == "rmsnorm_linear" and fn_rms_lin is not None:
                sig = inspect.signature(fn_rms_lin)
                with torch.no_grad():
                    def _f_rms() -> torch.Tensor:
                        kw = {"bias": b} if "bias" in sig.parameters else {}
                        return fn_rms_lin(x_in, norm_w, w, **kw) if kw else fn_rms_lin(x_in, norm_w, w, b)
                    fused_fwd_fn = _f_rms
                    r_fwd = _fmt_fwd(_bench_cuda_fn(fused_fwd_fn, warmup, iters), bf_fwd["median_ms"])

                if cls_rms_lin is not None:
                    mod_f = cls_rms_lin(K, N, bias=True).to(device=dev, dtype=torch.bfloat16)
                    xf = x_in.clone().requires_grad_(True)
                    cleanup_objs.extend([mod_f, xf])

                    def _fb_rms() -> None:
                        mod_f.zero_grad(set_to_none=True)
                        xf.grad = None
                        mod_f(xf).backward(dy)
                    fused_fb_fn = _fb_rms
                else:
                    xf = x_in.clone().requires_grad_(True)
                    nwf = norm_w.clone().requires_grad_(True)
                    wf = w.clone().requires_grad_(True)
                    bf_ = b.clone().requires_grad_(True)
                    cleanup_objs.extend([xf, nwf, wf, bf_])

                    def _fb_rms() -> None:
                        for t in (xf, nwf, wf, bf_):
                            t.grad = None
                        kw = {"bias": bf_} if "bias" in sig.parameters else {}
                        out = fn_rms_lin(xf, nwf, wf, **kw) if kw else fn_rms_lin(xf, nwf, wf, bf_)
                        out.backward(dy)
                    fused_fb_fn = _fb_rms

            elif op_kind == "swiglu_linear" and fn_swiglu_lin is not None:
                sig = inspect.signature(fn_swiglu_lin)
                with torch.no_grad():
                    def _f_sw() -> torch.Tensor:
                        kw = {"bias": b} if "bias" in sig.parameters else {}
                        return fn_swiglu_lin(x_in, w, **kw) if kw else fn_swiglu_lin(x_in, w, b)
                    fused_fwd_fn = _f_sw
                    r_fwd = _fmt_fwd(_bench_cuda_fn(fused_fwd_fn, warmup, iters), bf_fwd["median_ms"])

                if cls_swiglu_lin is not None:
                    mod_f = cls_swiglu_lin(K, N, bias=True).to(device=dev, dtype=torch.bfloat16)
                    xf = x_in.clone().requires_grad_(True)
                    cleanup_objs.extend([mod_f, xf])

                    def _fb_sw() -> None:
                        mod_f.zero_grad(set_to_none=True)
                        xf.grad = None
                        mod_f(xf).backward(dy)
                    fused_fb_fn = _fb_sw
                else:
                    xf = x_in.clone().requires_grad_(True)
                    wf = w.clone().requires_grad_(True)
                    bf_ = b.clone().requires_grad_(True)
                    cleanup_objs.extend([xf, wf, bf_])

                    def _fb_sw() -> None:
                        for t in (xf, wf, bf_):
                            t.grad = None
                        kw = {"bias": bf_} if "bias" in sig.parameters else {}
                        out = fn_swiglu_lin(xf, wf, **kw) if kw else fn_swiglu_lin(xf, wf, bf_)
                        out.backward(dy)
                    fused_fb_fn = _fb_sw

            elif op_kind == "gelu_linear" and fn_gelu_lin is not None:
                sig = inspect.signature(fn_gelu_lin)
                with torch.no_grad():
                    def _f_ge() -> torch.Tensor:
                        kw = {"bias": b} if "bias" in sig.parameters else {}
                        return fn_gelu_lin(x_in, w, **kw) if kw else fn_gelu_lin(x_in, w, b)
                    fused_fwd_fn = _f_ge
                    r_fwd = _fmt_fwd(_bench_cuda_fn(fused_fwd_fn, warmup, iters), bf_fwd["median_ms"])

                if cls_gelu_lin is not None:
                    mod_f = cls_gelu_lin(K, N, bias=True).to(device=dev, dtype=torch.bfloat16)
                    xf = x_in.clone().requires_grad_(True)
                    cleanup_objs.extend([mod_f, xf])

                    def _fb_ge() -> None:
                        mod_f.zero_grad(set_to_none=True)
                        xf.grad = None
                        mod_f(xf).backward(dy)
                    fused_fb_fn = _fb_ge
                else:
                    xf = x_in.clone().requires_grad_(True)
                    wf = w.clone().requires_grad_(True)
                    bf_ = b.clone().requires_grad_(True)
                    cleanup_objs.extend([xf, wf, bf_])

                    def _fb_ge() -> None:
                        for t in (xf, wf, bf_):
                            t.grad = None
                        kw = {"bias": bf_} if "bias" in sig.parameters else {}
                        out = fn_gelu_lin(xf, wf, **kw) if kw else fn_gelu_lin(xf, wf, bf_)
                        out.backward(dy)
                    fused_fb_fn = _fb_ge

            elif op_kind in ("linear_gelu", "linear_silu") and fn_lin_act is not None:
                act_name = "gelu" if op_kind == "linear_gelu" else "silu"
                sig = inspect.signature(fn_lin_act)
                act_kw = next((ak for ak in ("activation", "act", "act_type", "nonlinearity") if ak in sig.parameters), None)
                with torch.no_grad():
                    def _f_la() -> torch.Tensor:
                        kw: Dict[str, Any] = {}
                        if "bias" in sig.parameters:
                            kw["bias"] = b
                        if act_kw is not None:
                            kw[act_kw] = act_name
                        return fn_lin_act(x_in, w, **kw)
                    fused_fwd_fn = _f_la
                    r_fwd = _fmt_fwd(_bench_cuda_fn(fused_fwd_fn, warmup, iters), bf_fwd["median_ms"])

                xf = x_in.clone().requires_grad_(True)
                wf = w.clone().requires_grad_(True)
                bf_ = b.clone().requires_grad_(True)
                cleanup_objs.extend([xf, wf, bf_])

                def _fb_la() -> None:
                    for t in (xf, wf, bf_):
                        t.grad = None
                    kw: Dict[str, Any] = {}
                    if "bias" in sig.parameters:
                        kw["bias"] = bf_
                    if act_kw is not None:
                        kw[act_kw] = act_name
                    fn_lin_act(xf, wf, **kw).backward(dy)
                fused_fb_fn = _fb_la

            if fused_fwd_fn is not None and fused_fb_fn is not None:
                r_fb = _fmt_fb(_bench_cuda_fn(fused_fb_fn, warmup, iters), bf_fb["median_ms"])
                r_fwd["speedup_vs_2stage_unfused"] = round(unfused2_fwd["median_ms"] / r_fwd["median_ms"], 3)
                r_fwd["speedup_vs_3stage_naive"] = round(naive3_fwd["median_ms"] / r_fwd["median_ms"], 3)
                r_fb["speedup_vs_2stage_unfused"] = round(unfused2_fb["median_ms"] / r_fb["median_ms"], 3)
                r_fb["peak_vram_saved_vs_2stage_mib"] = round(
                    unfused2_fb["peak_vram_delta_mib"] - r_fb["peak_vram_delta_mib"], 3
                )
                fused_entry = {
                    "available": True,
                    "fwd": r_fwd,
                    "fwd_bwd": r_fb,
                    "hbm_traffic_saved_vs_2stage_mib": round(saved_vs_2stage_bytes / (1024.0 ** 2), 3),
                    "hbm_traffic_saved_vs_3stage_mib": round(saved_vs_3stage_bytes / (1024.0 ** 2), 3),
                    "hbm_traffic_saved_vs_3stage_pct": round(100.0 * saved_vs_3stage_bytes / max(baseline_3stage_bytes, 1.0), 2),
                }
            for o in cleanup_objs:
                del o
            _cleanup_cuda()
        except Exception as exc:
            fused_entry = {"available": False, "error": str(exc)}
            _cleanup_cuda()

        # 5) TransformerEngine NVFP4 comparison (when M, N, K pad32-compatible)
        pad32 = (M % 32 == 0 and N % 32 == 0 and K % 32 == 0)
        if not te_ok:
            te_entry: Dict[str, Any] = {"available": False, "reason": te_reason}
        elif not pad32:
            te_entry = {
                "available": False,
                "reason": f"Shape ({M},{K},{N}) not pad32-compatible",
            }
        else:
            try:
                nvfp4_recipe = te_recipe_cls(
                    disable_rht=True,
                    disable_stochastic_rounding=False,
                    disable_2d_quantization=False,
                )
                if op_kind == "rmsnorm_linear":
                    te_mod_op = te_mod.LayerNormLinear(K, N, bias=True, normalization="RMSNorm", params_dtype=torch.bfloat16).to(device=dev)
                else:
                    te_mod_op = te_mod.Linear(K, N, bias=True, params_dtype=torch.bfloat16).to(device=dev)

                xt = x_in.clone().requires_grad_(True)
                with torch.no_grad():
                    def _te_fwd() -> torch.Tensor:
                        with te_mod.autocast(enabled=True, recipe=nvfp4_recipe):
                            if op_kind == "swiglu_linear":
                                g, u = x_in.chunk(2, dim=-1)
                                return te_mod_op(F.silu(g) * u, is_first_microbatch=False)
                            if op_kind == "gelu_linear":
                                return te_mod_op(F.gelu(x_in), is_first_microbatch=False)
                            if op_kind == "linear_gelu":
                                return F.gelu(te_mod_op(x_in, is_first_microbatch=False))
                            if op_kind == "linear_silu":
                                return F.silu(te_mod_op(x_in, is_first_microbatch=False))
                            return te_mod_op(x_in, is_first_microbatch=False)

                    # Prime weight cache
                    _ = te_mod_op(
                        x_in[:, :K] if op_kind == "swiglu_linear" else x_in,
                        is_first_microbatch=True,
                    )
                    te_fwd = _fmt_fwd(_bench_cuda_fn(_te_fwd, warmup, iters), bf_fwd["median_ms"])

                def _te_fb() -> None:
                    te_mod_op.zero_grad(set_to_none=True)
                    xt.grad = None
                    with te_mod.autocast(enabled=True, recipe=nvfp4_recipe):
                        if op_kind == "swiglu_linear":
                            g, u = xt.chunk(2, dim=-1)
                            out = te_mod_op(F.silu(g) * u, is_first_microbatch=False)
                        elif op_kind == "gelu_linear":
                            out = te_mod_op(F.gelu(xt), is_first_microbatch=False)
                        elif op_kind == "linear_gelu":
                            out = F.gelu(te_mod_op(xt, is_first_microbatch=False))
                        elif op_kind == "linear_silu":
                            out = F.silu(te_mod_op(xt, is_first_microbatch=False))
                        else:
                            out = te_mod_op(xt, is_first_microbatch=False)
                    out.backward(dy)

                te_fb = _fmt_fb(_bench_cuda_fn(_te_fb, warmup, iters), bf_fb["median_ms"])
                te_entry = {"available": True, "fwd": te_fwd, "fwd_bwd": te_fb}
                del te_mod_op, xt
                _cleanup_cuda()
            except Exception as exc:
                te_entry = {"available": False, "error": str(exc)}
                _cleanup_cuda()

        results[name] = {
            "op_kind": op_kind,
            "M": M,
            "K": K,
            "N": N,
            "pad32_compatible": pad32,
            "pytorch_bf16": {"fwd": bf_fwd, "fwd_bwd": bf_fb},
            "naive_3stage_hif4": {"fwd": naive3_fwd},
            "unfused_2stage_hif4": {"fwd": unfused2_fwd, "fwd_bwd": unfused2_fb},
            "fused_compound_hif4": fused_entry,
            "te_nvfp4": te_entry,
        }

        del x_in, norm_w, w, b, dy, w_p, w_m
        _cleanup_cuda()
        if fused_entry.get("available"):
            print(
                f"[bench_hif4_ops][Compound] {name} ({M},{K},{N}): "
                f"fused_fwd={fused_entry['fwd']['median_ms']:.3f}ms "
                f"({fused_entry['fwd']['speedup_vs_2stage_unfused']:.2f}x vs 2stage, "
                f"{fused_entry['fwd']['speedup_vs_bf16']:.2f}x vs BF16)",
                flush=True,
            )
        else:
            print(f"[bench_hif4_ops][Compound] {name} ({M},{K},{N}): fused unavailable ({fused_entry})", flush=True)

    return results


EPILOGUE_QUANT_CASES: List[Tuple[str, str, int, int, int]] = [
    ("gemm_gelu_quant_vit_fc1", "gemm_gelu_quant", 2592, 1280, 6912),
    ("gemm_silu_quant_lm_qkv", "gemm_silu_quant", 968, 2048, 2560),
    ("gemm_gelu_quant_square_4096", "gemm_gelu_quant", 4096, 4096, 4096),
    ("gemm_swiglu_quant_lm_fc1", "gemm_swiglu_quant", 968, 2048, 22016),
    ("gemm_swiglu_quant_vit_fc1", "gemm_swiglu_quant", 2592, 1280, 6912),
    ("gemm_swiglu_quant_square_4096", "gemm_swiglu_quant", 4096, 4096, 8192),
]


def benchmark_epilogue_quant_fusion(
    cases: List[Tuple[str, str, int, int, int]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Benchmark holistic GEMM + Act/SwiGLU -> direct packed HiF4 output kernels."""
    dev = torch.device("cuda:0")
    fn_gaq = getattr(hif4_ops, "hif4_fused_gemm_act_quant", None)
    fn_gsq = getattr(hif4_ops, "hif4_fused_gemm_swiglu_quant", None)
    fn_gemm = getattr(hif4_ops, "hif4_gemm", None)
    fn_la = getattr(hif4_ops, "hif4_fused_linear_act", None)

    results: Dict[str, Any] = {}
    for name, op_kind, M, K, N in cases:
        check_thermal_safe(75.0)
        flops = 2.0 * M * N * K
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
        b = torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.05
        ap, am, _ = hif4_quantize(x)
        wp, wm, _ = hif4_quantize(w)

        bf16_mid_bytes = float(M * N * 2)
        saved_2stage_mib = (2.0 * bf16_mid_bytes) / (1024.0 ** 2)
        saved_3stage_mib = (4.0 * bf16_mid_bytes) / (1024.0 ** 2)

        def _fmt(rec: Dict[str, float], bf_ms: float) -> Dict[str, Any]:
            rec["effective_tflops"] = round(flops / (rec["median_ms"] * 1e-3) / 1e12, 3)
            rec["speedup_vs_bf16"] = round(bf_ms / rec["median_ms"], 3)
            return rec

        with torch.no_grad():
            def _bf16_ref() -> Any:
                z = F.linear(x, w, b)
                if op_kind == "gemm_swiglu_quant":
                    g, u = z.chunk(2, dim=-1)
                    return hif4_quantize(F.silu(g) * u)
                if op_kind == "gemm_silu_quant":
                    return hif4_quantize(F.silu(z))
                return hif4_quantize(F.gelu(z, approximate="tanh"))

            bf_rec = _bench_cuda_fn(_bf16_ref, warmup, iters)
            bf_rec["effective_tflops"] = round(flops / (bf_rec["median_ms"] * 1e-3) / 1e12, 3)
            bf_rec["speedup_vs_bf16"] = 1.0

            def _naive3() -> Any:
                z = fn_gemm(ap, am, wp, wm, bias=b, out_dtype=torch.bfloat16)
                if op_kind == "gemm_swiglu_quant":
                    g, u = z.chunk(2, dim=-1)
                    return hif4_quantize(F.silu(g) * u)
                if op_kind == "gemm_silu_quant":
                    return hif4_quantize(F.silu(z))
                return hif4_quantize(F.gelu(z, approximate="tanh"))

            n3_rec = _fmt(_bench_cuda_fn(_naive3, warmup, iters), bf_rec["median_ms"])

            def _unfused2() -> Any:
                z = fn_gemm(ap, am, wp, wm, bias=b, out_dtype=torch.bfloat16)
                if op_kind == "gemm_swiglu_quant":
                    return hif4_swiglu_quant(z)
                if op_kind == "gemm_silu_quant":
                    return hif4_silu_quant(z)
                return hif4_gelu_quant(z, approximate="tanh")

            u2_rec = _fmt(_bench_cuda_fn(_unfused2, warmup, iters), bf_rec["median_ms"])

            fused_rec: Dict[str, Any] = {"available": False}
            if op_kind == "gemm_swiglu_quant" and fn_gsq is not None:
                f_rec = _fmt(_bench_cuda_fn(lambda: fn_gsq(ap, am, wp, wm, bias=b), warmup, iters), bf_rec["median_ms"])
                f_rec["available"] = True
                f_rec["speedup_vs_2stage_unfused"] = round(u2_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["speedup_vs_3stage_naive"] = round(n3_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["peak_vram_saved_vs_2stage_mib"] = round(u2_rec["peak_vram_delta_mib"] - f_rec["peak_vram_delta_mib"], 3)
                f_rec["hbm_traffic_saved_vs_2stage_mib"] = round(saved_2stage_mib, 3)
                f_rec["hbm_traffic_saved_vs_3stage_mib"] = round(saved_3stage_mib, 3)
                fused_rec = f_rec
            elif op_kind in ("gemm_gelu_quant", "gemm_silu_quant") and fn_gaq is not None:
                act_name = "silu" if op_kind == "gemm_silu_quant" else "gelu"
                f_rec = _fmt(
                    _bench_cuda_fn(lambda: fn_gaq(ap, am, wp, wm, bias=b, activation=act_name), warmup, iters),
                    bf_rec["median_ms"],
                )
                f_rec["available"] = True
                f_rec["speedup_vs_2stage_unfused"] = round(u2_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["speedup_vs_3stage_naive"] = round(n3_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["peak_vram_saved_vs_2stage_mib"] = round(u2_rec["peak_vram_delta_mib"] - f_rec["peak_vram_delta_mib"], 3)
                f_rec["hbm_traffic_saved_vs_2stage_mib"] = round(saved_2stage_mib, 3)
                f_rec["hbm_traffic_saved_vs_3stage_mib"] = round(saved_3stage_mib, 3)
                if fn_la is not None:
                    e2e_rec = _fmt(
                        _bench_cuda_fn(lambda: fn_la(x, w, bias=b, activation=act_name, output_hif4=True), warmup, iters),
                        bf_rec["median_ms"],
                    )
                    f_rec["e2e_quant_in_and_out"] = e2e_rec
                fused_rec = f_rec

        results[name] = {
            "op_kind": op_kind,
            "M": M,
            "K": K,
            "N": N,
            "pytorch_bf16_plus_quant": bf_rec,
            "naive_3stage_hif4": n3_rec,
            "unfused_2stage_hif4": u2_rec,
            "fused_epilogue_quant_hif4": fused_rec,
        }
        del x, w, b, ap, am, wp, wm
        _cleanup_cuda()
        if fused_rec.get("available"):
            print(
                f"[bench_hif4_ops][EpilogueQuant] {name} ({M},{K},{N}): "
                f"fused={fused_rec['median_ms']:.3f}ms ({fused_rec['effective_tflops']:.1f} TF/s, "
                f"{fused_rec['speedup_vs_2stage_unfused']:.2f}x vs 2stage, "
                f"saved {fused_rec['peak_vram_saved_vs_2stage_mib']:.1f} MiB)",
                flush=True,
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SM120 HiFloat4 microbenchmark suite")
    parser.add_argument("--output", type=str, default=DEFAULT_OUT, help="Output JSON path")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations")
    parser.add_argument("--skip-gemm", action="store_true", help="Skip GEMM benchmarks")
    parser.add_argument("--skip-fused", action="store_true", help="Skip quant/fused benchmarks")
    parser.add_argument("--skip-compound", action="store_true", help="Skip holistic compound fusion benchmarks")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_hif4_ops.py")

    thermal0 = check_thermal_safe(75.0)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "meta": {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "warmup": args.warmup,
            "iters": args.iters,
            "memory_fraction_cap": 0.76,
            "initial_thermal": thermal0,
        }
    }

    if not args.skip_gemm:
        payload["gemm_benchmarks"] = benchmark_gemms(GEMM_SHAPES, warmup=args.warmup, iters=args.iters)
    if not args.skip_fused:
        payload["quant_and_fused_benchmarks"] = benchmark_quant_and_fused(
            FUSED_SHAPES, warmup=args.warmup, iters=args.iters
        )
    if not args.skip_compound:
        payload["compound_fusion_benchmarks"] = benchmark_compound_fusion(
            COMPOUND_BENCH_CASES, warmup=args.warmup, iters=args.iters
        )
        payload["epilogue_quant_fusion_benchmarks"] = benchmark_epilogue_quant_fusion(
            EPILOGUE_QUANT_CASES, warmup=args.warmup, iters=args.iters
        )

    payload["meta"]["final_thermal"] = check_thermal_safe(75.0)

    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[bench_hif4_ops] Saved benchmark JSON -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
