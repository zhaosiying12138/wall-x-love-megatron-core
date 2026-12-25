"""Standalone SM120 Microbenchmark Harness for `hif8_ops` vs. PyTorch BF16 and TE FP8.

Benchmarks:
  1. `HiF8Linear` / GEMM (`Y`, `dX`, `dW`, `3gemm_sum`, and `e2e_fwd_bwd`) across VLA shapes
     (`Action fc1`, `Merger fc1/fc2`, `LM qkv/o_proj/fc1/fc2`, `ViT qkv/fc1/fc2`), `4096^3`,
     and `8192^3`, comparing `hif8_ops` vs. PyTorch BF16 and TransformerEngine FP8 (when supported).
  2. Fused Varlen `HiF8` SDPA forward + backward (`MoT` GQA `16/2` `hd=128` at `L=128, 256, 512`,
     and `ViT` MHA `16/16` `hd=80`) vs. PyTorch `scaled_dot_product_attention` BF16 and TE
     `DotProductAttention` BF16.
  3. Fused `HiF8` quant & epilogue ops (`hif8_rmsnorm_quant`, `hif8_swiglu_quant`,
     `hif8_fused_gemm_act_quant`, `hif8_fused_gemm_swiglu_quant`) vs. unfused baselines.

Hardware Safety Interlocks (RTX 5090 Laptop 24 GB / SM120):
  - `torch.cuda.set_per_process_memory_fraction(0.76, device=0)`
  - Zero spin-warmup loops
  - `nvidia-smi` thermal check pausing 5s if GPU temperature >= 75 C

Default output JSON:
  `/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif8_op_bench.json`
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
import types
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

import hif8_ops

DEFAULT_OUT = "/home/zhaosiying/teamwork_projects/hifloat4_training_blog/results/hif8_op_bench.json"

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

SDPA_CASES: List[Tuple[str, int, int, int, int, int, bool]] = [
    # (name, B_docs, doc_len, h_q, h_kv, hd, causal)
    ("mot_gqa_L128", 4, 128, 16, 2, 128, True),
    ("mot_gqa_L256", 4, 256, 16, 2, 128, True),
    ("mot_gqa_L512", 4, 512, 16, 2, 128, True),
    ("vit_mha_hd80_L81", 8, 81, 16, 16, 80, False),
    ("vit_mha_hd80_L324", 4, 324, 16, 16, 80, False),
]

FUSED_QUANT_SHAPES: List[Tuple[str, int, int]] = [
    ("action_1024", 40, 1024),
    ("merger_5120", 648, 5120),
    ("lm_hidden_2048", 968, 2048),
    ("lm_mlp_11008", 968, 11008),
    ("vit_hidden_1280", 2592, 1280),
    ("square_4096", 4096, 4096),
]

EPILOGUE_CASES: List[Tuple[str, str, int, int, int]] = [
    ("gemm_gelu_quant_vit_fc1", "gemm_gelu_quant", 2592, 1280, 6912),
    ("gemm_silu_quant_lm_qkv", "gemm_silu_quant", 968, 2048, 2560),
    ("gemm_swiglu_quant_lm_fc1", "gemm_swiglu_quant", 968, 2048, 22016),
    ("gemm_swiglu_quant_vit_fc1", "gemm_swiglu_quant", 2592, 1280, 6912),
]


# ---------------------------------------------------------------------------
# Hardware Safety & Timing
# ---------------------------------------------------------------------------

def check_thermal_safe(max_temp_c: float = 75.0) -> Dict[str, float]:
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
            print(f"[bench_hif8_ops][ThermalGuard] GPU {info['temp_c']:.0f}C >= {max_temp_c:.0f}C; cooling 5s...", flush=True)
            time.sleep(5.0)
            info = _query()
        return info
    except Exception:
        return {"temp_c": 0.0, "power_w": 0.0, "mem_mib": 0.0}


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bench_cuda_fn(fn: Callable[[], Any], warmup: int = 8, iters: int = 30) -> Dict[str, float]:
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
    delta_mib = max(0.0, float(torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 ** 2))
    return {
        "median_ms": round(float(st.median(times_ms)), 4),
        "min_ms": round(float(min(times_ms)), 4),
        "peak_vram_delta_mib": round(delta_mib, 3),
    }


def _unpack_q(res: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if torch.is_tensor(res):
        return res, None
    if hasattr(res, "data") and hasattr(res, "scale"):
        return res.data, res.scale
    if isinstance(res, (tuple, list)):
        return (res[0], None) if len(res) == 1 else (res[0], res[1])
    raise TypeError(f"Unexpected HiF8 quantize return type: {type(res)}")


def _call_hif8_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    q_fn = hif8_ops.hif8_quantize
    g_fn = hif8_ops.hif8_gemm
    ap, sa = _unpack_q(q_fn(a))
    bp, sb = _unpack_q(q_fn(b))
    sig = inspect.signature(g_fn)
    kw: Dict[str, Any] = {}
    if "out_dtype" in sig.parameters:
        kw["out_dtype"] = a.dtype
    if sa is not None and "scale_a" in sig.parameters:
        kw["scale_a"] = sa
        kw["scale_b"] = sb
        return g_fn(ap, bp, **kw)
    return g_fn(ap, bp, **kw) if sa is None else g_fn(ap, sa, bp, sb, **kw)


def _check_te_fp8() -> Tuple[bool, Optional[Any], Optional[Any], Optional[Any], str]:
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Float8BlockScaling

        avail = te.is_fp8_available()
        ok = bool(avail[0] if isinstance(avail, tuple) else avail)
        if not ok:
            return False, None, None, None, "te.is_fp8_available() == False"
        return True, te, DelayedScaling, Float8BlockScaling, "ok"
    except Exception as exc:
        return False, None, None, None, str(exc)


# ---------------------------------------------------------------------------
# Benchmark 1: HiF8 GEMM (`Y`, `dX`, `dW`, 3-GEMM, and `HiF8Linear` fwd+bwd)
# ---------------------------------------------------------------------------

def benchmark_gemms(shapes: List[Tuple[str, int, int, int]], warmup: int, iters: int) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    te_ok, te_mod, te_del_cls, te_blk_cls, te_reason = _check_te_fp8()
    HiF8Linear = hif8_ops.HiF8Linear
    results: Dict[str, Any] = {}

    for name, M, K, N in shapes:
        check_thermal_safe(75.0)
        s_iters = min(iters, 20) if max(M, N, K) >= 8192 else iters
        s_warm = min(warmup, 5) if max(M, N, K) >= 8192 else warmup

        flops_single = 2.0 * M * N * K
        flops_3gemm = 6.0 * M * N * K
        pad16 = (M % 16 == 0 and N % 16 == 0 and K % 16 == 0)

        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
        dy = torch.randn((M, N), device=dev, dtype=torch.bfloat16) / math.sqrt(N)
        w_t = w.t().contiguous()
        dy_t = dy.t().contiguous()
        x_t = x.t().contiguous()

        def _add_tf(rec: Dict[str, float], flops: float) -> Dict[str, float]:
            rec["effective_tflops"] = round(flops / (rec["median_ms"] * 1e-3) / 1e12, 3)
            return rec

        # 1) PyTorch BF16
        with torch.no_grad():
            bf_y = _add_tf(_bench_cuda_fn(lambda: F.linear(x, w), s_warm, s_iters), flops_single)
            bf_dx = _add_tf(_bench_cuda_fn(lambda: F.linear(dy, w_t), s_warm, s_iters), flops_single)
            bf_dw = _add_tf(_bench_cuda_fn(lambda: F.linear(dy_t, x_t), s_warm, s_iters), flops_single)
        bf_3_ms = bf_y["median_ms"] + bf_dx["median_ms"] + bf_dw["median_ms"]

        lin_bf16 = nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
        xb = x.clone().requires_grad_(True)

        def _bf_e2e() -> None:
            lin_bf16.zero_grad(set_to_none=True)
            xb.grad = None
            lin_bf16(xb).backward(dy)

        bf_e2e = _add_tf(_bench_cuda_fn(_bf_e2e, s_warm, s_iters), flops_3gemm)
        bf_e2e["speedup_vs_bf16"] = 1.0
        del lin_bf16, xb
        _cleanup_cuda()

        # 2) HiF8
        with torch.no_grad():
            h8_y = _add_tf(_bench_cuda_fn(lambda: _call_hif8_gemm(x, w), s_warm, s_iters), flops_single)
            h8_y["speedup_vs_bf16"] = round(bf_y["median_ms"] / h8_y["median_ms"], 3)
            h8_dx = _add_tf(_bench_cuda_fn(lambda: _call_hif8_gemm(dy, w_t), s_warm, s_iters), flops_single)
            h8_dx["speedup_vs_bf16"] = round(bf_dx["median_ms"] / h8_dx["median_ms"], 3)
            h8_dw = _add_tf(_bench_cuda_fn(lambda: _call_hif8_gemm(dy_t, x_t), s_warm, s_iters), flops_single)
            h8_dw["speedup_vs_bf16"] = round(bf_dw["median_ms"] / h8_dw["median_ms"], 3)
        h8_3_ms = h8_y["median_ms"] + h8_dx["median_ms"] + h8_dw["median_ms"]

        mod_h8 = HiF8Linear(K, N, bias=False).to(device=dev, dtype=torch.bfloat16)
        xh = x.clone().requires_grad_(True)

        def _h8_e2e() -> None:
            mod_h8.zero_grad(set_to_none=True)
            xh.grad = None
            mod_h8(xh).backward(dy)

        h8_e2e = _add_tf(_bench_cuda_fn(_h8_e2e, s_warm, s_iters), flops_3gemm)
        h8_e2e["speedup_vs_bf16"] = round(bf_e2e["median_ms"] / h8_e2e["median_ms"], 3)
        del mod_h8, xh
        _cleanup_cuda()

        # 3) TE FP8 (when pad16-compatible)
        if not te_ok:
            te_fp8_entry: Dict[str, Any] = {"available": False, "reason": te_reason}
        elif not pad16:
            te_fp8_entry = {"available": False, "reason": f"Shape ({M},{K},{N}) not pad16-compatible"}
        else:
            try:
                te_lin = te_mod.Linear(K, N, bias=False, params_dtype=torch.bfloat16).to(device=dev)
                xt = x.clone().requires_grad_(True)
                te_fp8_entry = {"available": True}
                for rname, rec_obj in (("fp8_delayed", te_del_cls()), ("fp8_block", te_blk_cls())):
                    def _te_e2e() -> None:
                        te_lin.zero_grad(set_to_none=True)
                        xt.grad = None
                        with te_mod.autocast(enabled=True, recipe=rec_obj):
                            out = te_lin(xt)
                        out.backward(dy)

                    r_e2e = _add_tf(_bench_cuda_fn(_te_e2e, s_warm, s_iters), flops_3gemm)
                    r_e2e["speedup_vs_bf16"] = round(bf_e2e["median_ms"] / r_e2e["median_ms"], 3)
                    te_fp8_entry[rname] = r_e2e
                del te_lin, xt
                _cleanup_cuda()
            except Exception as exc:
                te_fp8_entry = {"available": False, "error": str(exc)}
                _cleanup_cuda()

        results[name] = {
            "M": M,
            "K": K,
            "N": N,
            "pad16_compatible": pad16,
            "bf16": {
                "Y": bf_y,
                "dX": bf_dx,
                "dW": bf_dw,
                "3gemm_sum": {
                    "median_ms": round(bf_3_ms, 4),
                    "effective_tflops": round(flops_3gemm / (bf_3_ms * 1e-3) / 1e12, 3),
                    "speedup_vs_bf16": 1.0,
                },
                "e2e_fwd_bwd": bf_e2e,
            },
            "hif8": {
                "Y": h8_y,
                "dX": h8_dx,
                "dW": h8_dw,
                "3gemm_sum": {
                    "median_ms": round(h8_3_ms, 4),
                    "effective_tflops": round(flops_3gemm / (h8_3_ms * 1e-3) / 1e12, 3),
                    "speedup_vs_bf16": round(bf_3_ms / h8_3_ms, 3),
                },
                "e2e_fwd_bwd": h8_e2e,
            },
            "te_fp8": te_fp8_entry,
        }
        del x, w, dy, w_t, dy_t, x_t
        _cleanup_cuda()
        print(
            f"[bench_hif8_ops][GEMM] {name} ({M},{K},{N}): "
            f"HiF8 e2e={h8_e2e['median_ms']:.3f}ms ({h8_e2e['effective_tflops']:.1f} TF/s, "
            f"{h8_e2e['speedup_vs_bf16']:.2f}x vs BF16)",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Fused Varlen GQA HiF8 SDPA vs. PyTorch SDPA & TE Attention
# ---------------------------------------------------------------------------

def benchmark_sdpa_varlen(
    cases: List[Tuple[str, int, int, int, int, int, bool]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    sdpa_fn = getattr(hif8_ops, "hif8_sdpa_varlen", None) or getattr(hif8_ops, "hif8_sdpa")
    sdpa_sig = inspect.signature(sdpa_fn)
    results: Dict[str, Any] = {}

    for name, B_docs, doc_len, h_q, h_kv, hd, causal in cases:
        check_thermal_safe(75.0)
        T = B_docs * doc_len
        cu = torch.arange(0, T + 1, doc_len, dtype=torch.int32, device=dev)
        # Attention FLOPs per doc: 2 * 2 * L^2 * h_q * hd * (0.5 if causal else 1.0) fwd, ~3.5x for fwd+bwd
        attn_scale_c = 0.5 if causal else 1.0
        flops_fwd = float(B_docs * 4.0 * (doc_len ** 2) * h_q * hd * attn_scale_c)
        flops_fb = flops_fwd * 3.5

        q = (torch.randn((T, h_q, hd), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        k = (torch.randn((T, h_kv, hd), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        v = (torch.randn((T, h_kv, hd), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        do = torch.randn((T, h_q, hd), device=dev, dtype=torch.bfloat16) * 0.2

        # 1) PyTorch BF16 SDPA (batched view [B_docs, h_q, doc_len, hd])
        qb = q.view(B_docs, doc_len, h_q, hd).transpose(1, 2).contiguous().detach().requires_grad_(True)
        kb = k.view(B_docs, doc_len, h_kv, hd).transpose(1, 2)
        vb = v.view(B_docs, doc_len, h_kv, hd).transpose(1, 2)
        if h_kv != h_q:
            kb = kb.repeat_interleave(h_q // h_kv, dim=1)
            vb = vb.repeat_interleave(h_q // h_kv, dim=1)
        kb = kb.contiguous().detach().requires_grad_(True)
        vb = vb.contiguous().detach().requires_grad_(True)
        dob = do.view(B_docs, doc_len, h_q, hd).transpose(1, 2).contiguous()

        with torch.no_grad():
            pt_fwd = _bench_cuda_fn(lambda: F.scaled_dot_product_attention(qb, kb, vb, is_causal=causal), warmup, iters)
            pt_fwd["effective_tflops"] = round(flops_fwd / (pt_fwd["median_ms"] * 1e-3) / 1e12, 3)

        def _pt_fb() -> None:
            for t in (qb, kb, vb):
                t.grad = None
            out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=causal)
            out.backward(dob)

        pt_fb = _bench_cuda_fn(_pt_fb, warmup, iters)
        pt_fb["effective_tflops"] = round(flops_fb / (pt_fb["median_ms"] * 1e-3) / 1e12, 3)
        del qb, kb, vb, dob
        _cleanup_cuda()

        # 2) HiF8 Varlen SDPA
        def _call_hif8_sdpa() -> torch.Tensor:
            kw: Dict[str, Any] = {}
            if "causal" in sdpa_sig.parameters:
                kw["causal"] = causal
            elif "is_causal" in sdpa_sig.parameters:
                kw["is_causal"] = causal
            if "max_seqlen_q" in sdpa_sig.parameters:
                kw["max_seqlen_q"] = doc_len
                kw["max_seqlen_k"] = doc_len
            elif "max_seqlen" in sdpa_sig.parameters:
                kw["max_seqlen"] = doc_len
            if "cu_seqlens" in sdpa_sig.parameters:
                return sdpa_fn(q, k, v, cu_seqlens=cu, **kw)
            if "cu_seqlens_q" in sdpa_sig.parameters and "cu_seqlens_k" in sdpa_sig.parameters:
                return sdpa_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, **kw)
            if "cu_seqlens_q" in sdpa_sig.parameters:
                return sdpa_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_kv=cu, **kw)
            return sdpa_fn(q, k, v, cu, doc_len, causal) if len(sdpa_sig.parameters) >= 6 else sdpa_fn(q, k, v, cu, causal)

        with torch.no_grad():
            h8_fwd = _bench_cuda_fn(_call_hif8_sdpa, warmup, iters)
            h8_fwd["effective_tflops"] = round(flops_fwd / (h8_fwd["median_ms"] * 1e-3) / 1e12, 3)
            h8_fwd["speedup_vs_pytorch_sdpa"] = round(pt_fwd["median_ms"] / h8_fwd["median_ms"], 3)

        def _h8_fb() -> None:
            for t in (q, k, v):
                t.grad = None
            out = _call_hif8_sdpa()
            if out.ndim == 2:
                out = out.view(T, h_q, hd)
            out.backward(do)

        h8_fb = _bench_cuda_fn(_h8_fb, warmup, iters)
        h8_fb["effective_tflops"] = round(flops_fb / (h8_fb["median_ms"] * 1e-3) / 1e12, 3)
        h8_fb["speedup_vs_pytorch_sdpa"] = round(pt_fb["median_ms"] / h8_fb["median_ms"], 3)

        # 3) TE DotProductAttention BF16 (optional baseline)
        te_attn_entry: Dict[str, Any] = {"available": False}
        try:
            from megatron.core.extensions.transformer_engine import TEDotProductAttention
            from megatron.core.packed_seq_params import PackedSeqParams
            from megatron.core.transformer.enums import AttnBackend, AttnMaskType
            from megatron.core.transformer.transformer_config import TransformerConfig

            tcfg = TransformerConfig(
                num_layers=1,
                hidden_size=h_q * hd,
                num_attention_heads=h_q,
                num_query_groups=h_kv,
                kv_channels=hd,
                bf16=True,
                params_dtype=torch.bfloat16,
                variable_seq_lengths=True,
                attention_backend=AttnBackend.auto,
            )
            mtype = AttnMaskType.padding_causal if causal else AttnMaskType.padding
            te_attn = TEDotProductAttention(
                config=tcfg,
                layer_number=1,
                attn_mask_type=mtype,
                attention_type="self",
                attention_dropout=0.0,
            ).to(dev)
            psp = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=doc_len, max_seqlen_kv=doc_len)
            do_2d = do.view(T, h_q * hd)
            with torch.no_grad():
                te_fwd = _bench_cuda_fn(lambda: te_attn(q, k, v, None, attn_mask_type=mtype, packed_seq_params=psp), warmup, iters)
                te_fwd["effective_tflops"] = round(flops_fwd / (te_fwd["median_ms"] * 1e-3) / 1e12, 3)

            def _te_fb() -> None:
                for t in (q, k, v):
                    t.grad = None
                te_attn(q, k, v, None, attn_mask_type=mtype, packed_seq_params=psp).backward(do_2d)

            te_fb = _bench_cuda_fn(_te_fb, warmup, iters)
            te_fb["effective_tflops"] = round(flops_fb / (te_fb["median_ms"] * 1e-3) / 1e12, 3)
            te_attn_entry = {"available": True, "fwd": te_fwd, "fwd_bwd": te_fb}
            h8_fwd["speedup_vs_te_bf16"] = round(te_fwd["median_ms"] / h8_fwd["median_ms"], 3)
            h8_fb["speedup_vs_te_bf16"] = round(te_fb["median_ms"] / h8_fb["median_ms"], 3)
            del te_attn, psp, do_2d
            _cleanup_cuda()
        except Exception as exc:
            te_attn_entry = {"available": False, "reason": str(exc)}
            _cleanup_cuda()

        results[name] = {
            "B_docs": B_docs,
            "doc_len": doc_len,
            "T": T,
            "h_q": h_q,
            "h_kv": h_kv,
            "hd": hd,
            "causal": causal,
            "pytorch_sdpa_bf16": {"fwd": pt_fwd, "fwd_bwd": pt_fb},
            "hif8_sdpa_varlen": {"fwd": h8_fwd, "fwd_bwd": h8_fb},
            "te_dot_product_attn_bf16": te_attn_entry,
        }
        del q, k, v, do, cu
        _cleanup_cuda()
        print(
            f"[bench_hif8_ops][SDPA] {name} (T={T}, {h_q}/{h_kv}, hd={hd}): "
            f"HiF8 fwd={h8_fwd['median_ms']:.3f}ms ({h8_fwd['speedup_vs_pytorch_sdpa']:.2f}x vs PT), "
            f"fwd+bwd={h8_fb['median_ms']:.3f}ms ({h8_fb['speedup_vs_pytorch_sdpa']:.2f}x vs PT)",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Benchmark 3: Fused HiF8 Quant & Epilogue Ops
# ---------------------------------------------------------------------------

def benchmark_fused_ops(
    quant_shapes: List[Tuple[str, int, int]],
    epilogue_cases: List[Tuple[str, str, int, int, int]],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    quant_res: Dict[str, Any] = {}

    for name, M, K in quant_shapes:
        check_thermal_safe(75.0)
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        x2 = torch.randn((M, 2 * K), device=dev, dtype=torch.bfloat16)
        w = torch.randn((K,), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
        bf16_bytes = float(M * K * 2)
        hif8_bytes = float(M * K * 1)

        def _bw(fn: Callable[[], Any], b_moved: float) -> Dict[str, float]:
            r = _bench_cuda_fn(fn, warmup, iters)
            r["effective_bandwidth_gbps"] = round(b_moved / (r["median_ms"] * 1e-3) / 1e9, 2)
            return r

        q1d = _bw(lambda: hif8_ops.hif8_quantize(x), bf16_bytes + hif8_bytes)
        qp, qs = _unpack_q(hif8_ops.hif8_quantize(x))
        dq = _bw(
            lambda: hif8_ops.hif8_dequantize(qp, qs) if qs is not None else hif8_ops.hif8_dequantize(qp),
            hif8_bytes + bf16_bytes,
        )

        f_rms = _bw(lambda: hif8_ops.hif8_rmsnorm_quant(x, w, 1e-6), bf16_bytes + K * 2.0 + hif8_bytes)

        def _u_rms() -> Any:
            xf = x.float()
            y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
            return hif8_ops.hif8_quantize(y)

        u_rms = _bw(_u_rms, bf16_bytes + K * 2.0 + hif8_bytes)

        f_sw = _bw(lambda: hif8_ops.hif8_swiglu_quant(x2), 2.0 * bf16_bytes + hif8_bytes)

        def _u_sw() -> Any:
            g, u = x2.chunk(2, dim=-1)
            return hif8_ops.hif8_quantize(F.silu(g) * u)

        u_sw = _bw(_u_sw, 2.0 * bf16_bytes + hif8_bytes)

        quant_res[name] = {
            "M": M,
            "K": K,
            "quantize": q1d,
            "dequantize": dq,
            "rmsnorm_hif8": {
                "fused": f_rms,
                "unfused": u_rms,
                "speedup_vs_unfused": round(u_rms["median_ms"] / f_rms["median_ms"], 3),
                "peak_memory_reduction_mib": round(u_rms["peak_vram_delta_mib"] - f_rms["peak_vram_delta_mib"], 3),
            },
            "swiglu_hif8": {
                "fused": f_sw,
                "unfused": u_sw,
                "speedup_vs_unfused": round(u_sw["median_ms"] / f_sw["median_ms"], 3),
                "peak_memory_reduction_mib": round(u_sw["peak_vram_delta_mib"] - f_sw["peak_vram_delta_mib"], 3),
            },
        }
        del x, x2, w, qp, qs
        _cleanup_cuda()

    epilogue_res: Dict[str, Any] = {}
    fn_gaq = getattr(hif8_ops, "hif8_fused_gemm_act_quant", None)
    fn_gsq = getattr(hif8_ops, "hif8_fused_gemm_swiglu_quant", None)

    for name, op_kind, M, K, N in epilogue_cases:
        check_thermal_safe(75.0)
        flops = 2.0 * M * N * K
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
        b = torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.05
        ap, sa = _unpack_q(hif8_ops.hif8_quantize(x))
        wp, sw = _unpack_q(hif8_ops.hif8_quantize(w))

        def _fmt(rec: Dict[str, float], ref_ms: Optional[float] = None) -> Dict[str, Any]:
            rec["effective_tflops"] = round(flops / (rec["median_ms"] * 1e-3) / 1e12, 3)
            if ref_ms is not None:
                rec["speedup_vs_bf16"] = round(ref_ms / rec["median_ms"], 3)
            return rec

        with torch.no_grad():
            def _bf() -> Any:
                z = F.linear(x, w, b)
                if op_kind == "gemm_swiglu_quant":
                    g, u = z.chunk(2, dim=-1)
                    return hif8_ops.hif8_quantize(F.silu(g) * u)
                return hif8_ops.hif8_quantize(F.silu(z) if op_kind == "gemm_silu_quant" else F.gelu(z, approximate="tanh"))

            bf_rec = _fmt(_bench_cuda_fn(_bf, warmup, iters))
            bf_rec["speedup_vs_bf16"] = 1.0

            def _u2() -> Any:
                g_sig = inspect.signature(hif8_ops.hif8_gemm)
                kw: Dict[str, Any] = {"bias": b} if "bias" in g_sig.parameters else {}
                if sa is not None and "scale_a" in g_sig.parameters:
                    kw["scale_a"] = sa
                    kw["scale_b"] = sw
                    z = hif8_ops.hif8_gemm(ap, wp, **kw)
                else:
                    z = hif8_ops.hif8_gemm(ap, wp, **kw) if sa is None else hif8_ops.hif8_gemm(ap, sa, wp, sw, **kw)
                if "bias" not in g_sig.parameters:
                    z = z + b
                if op_kind == "gemm_swiglu_quant":
                    return hif8_ops.hif8_swiglu_quant(z)
                act_z = F.silu(z) if op_kind == "gemm_silu_quant" else F.gelu(z, approximate="tanh")
                return hif8_ops.hif8_quantize(act_z)

            u2_rec = _fmt(_bench_cuda_fn(_u2, warmup, iters), bf_rec["median_ms"])

            f_rec: Dict[str, Any] = {"available": False}
            if op_kind == "gemm_swiglu_quant" and fn_gsq is not None:
                gsq_sig = inspect.signature(fn_gsq)
                def _f_sw() -> Any:
                    if sa is not None and "scale_a" in gsq_sig.parameters:
                        return fn_gsq(ap, wp, bias=b, scale_a=sa, scale_b=sw)
                    return fn_gsq(ap, wp, bias=b) if sa is None else fn_gsq(ap, sa, wp, sw, bias=b)
                f_rec = _fmt(_bench_cuda_fn(_f_sw, warmup, iters), bf_rec["median_ms"])
                f_rec["available"] = True
                f_rec["speedup_vs_2stage_unfused"] = round(u2_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["peak_vram_saved_vs_2stage_mib"] = round(u2_rec["peak_vram_delta_mib"] - f_rec["peak_vram_delta_mib"], 3)
            elif op_kind in ("gemm_gelu_quant", "gemm_silu_quant") and fn_gaq is not None:
                act_name = "silu" if op_kind == "gemm_silu_quant" else "gelu"
                gaq_sig = inspect.signature(fn_gaq)
                def _f_ga() -> Any:
                    kw: Dict[str, Any] = {"bias": b}
                    if "act" in gaq_sig.parameters:
                        kw["act"] = act_name
                    elif "activation" in gaq_sig.parameters:
                        kw["activation"] = act_name
                    if sa is not None and "scale_a" in gaq_sig.parameters:
                        kw["scale_a"] = sa
                        kw["scale_b"] = sw
                        return fn_gaq(ap, wp, **kw)
                    return fn_gaq(ap, wp, **kw) if sa is None else fn_gaq(ap, sa, wp, sw, **kw)
                f_rec = _fmt(_bench_cuda_fn(_f_ga, warmup, iters), bf_rec["median_ms"])
                f_rec["available"] = True
                f_rec["speedup_vs_2stage_unfused"] = round(u2_rec["median_ms"] / f_rec["median_ms"], 3)
                f_rec["peak_vram_saved_vs_2stage_mib"] = round(u2_rec["peak_vram_delta_mib"] - f_rec["peak_vram_delta_mib"], 3)

        epilogue_res[name] = {
            "op_kind": op_kind,
            "M": M,
            "K": K,
            "N": N,
            "pytorch_bf16_plus_quant": bf_rec,
            "unfused_2stage_hif8": u2_rec,
            "fused_epilogue_quant_hif8": f_rec,
        }
        del x, w, b, ap, wp, sa, sw
        _cleanup_cuda()

    return {"quant_and_norm_act": quant_res, "epilogue_quant_fusion": epilogue_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="SM120 HiFloat8 microbenchmark suite")
    parser.add_argument("--output", type=str, default=DEFAULT_OUT, help="Output JSON path")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations")
    parser.add_argument("--skip-gemm", action="store_true")
    parser.add_argument("--skip-sdpa", action="store_true")
    parser.add_argument("--skip-fused", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_hif8_ops.py")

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
    if not args.skip_sdpa:
        payload["sdpa_varlen_benchmarks"] = benchmark_sdpa_varlen(SDPA_CASES, warmup=args.warmup, iters=args.iters)
    if not args.skip_fused:
        payload["fused_ops_benchmarks"] = benchmark_fused_ops(
            FUSED_QUANT_SHAPES, EPILOGUE_CASES, warmup=args.warmup, iters=args.iters
        )

    payload["meta"]["final_thermal"] = check_thermal_safe(75.0)

    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[bench_hif8_ops] Saved benchmark JSON -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
