"""Black-box unit, numerical fidelity, and autograd tests for `hif4_ops`.

Strictly grounded in `SPEC.md` §1-§3 and `hifloat4_cann_spec_and_literature.md`:
  1. E6M2 boundary/NaN/zero-block/tiny-scale (`0x00 -> 2^-48`, `0xFE -> 49152.0`, `0xFF -> NaN`),
     S1P2 4-bit table, E1_8 / E1_16 micro-exponents, and non-64-aligned padding isolation
     (`max_abs_diff <= 1e-6` in FP32 vs CANN spec & `hif4_ops.reference`).
  2. Stochastic rounding unbiasedness (`1/K` MSE decay slope in `-1.0 +/- 0.15` over
     `K in {1, 4, 16, 64, 256}`).
  3. SM120 GEMM Path A (`s4_karatsuba`), Path B (`bf16_tc`), and `auto` across non-64-aligned
     edge shape `(37, 80, 100)` + representative `WallOssMcore` VLA shapes + `(4096, 4096, 4096)`
     for forward/backward (`Y`, `dX`, `dW`, `db`), `[T, 1, H]` 3D inputs, and batched `hif4_matmul`
     (`cos >= 0.9999`, `rel_rmse <= 1e-3` against `hif4_ops.reference`).
  4. Fused ops (`RMSNorm+HiF4`, `LayerNorm+HiF4`, `SiLU+HiF4`, `SwiGLU+HiF4`, `GELU+HiF4`)
     forward fidelity (`cos >= 0.9999`, `rel_err <= 2e-3`) and backward autograd gradient checks
     against PyTorch FP32/BF16 references.

Compatible with both `pytest` and standalone execution (`python tests/test_hif4_ops.py`).
"""
from __future__ import annotations

import gc
import inspect
import math
from pathlib import Path
import sys
import unittest
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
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
    hif4_matmul,
    hif4_quantize,
    hif4_rmsnorm_quant,
    hif4_silu_quant,
    hif4_swiglu_quant,
)
from hif4_ops import reference as hif4_ref


# ---------------------------------------------------------------------------
# Independent CANN Ground-Truth Helpers (Never Imported from Implementation)
# ---------------------------------------------------------------------------

def _e6m2_scale_exact(code: int) -> float:
    """Exact E6M2 -> float value per CANN spec (`0xFF` is NaN)."""
    if code == 0xFF:
        return float("nan")
    exp = (code >> 2) & 0x3F
    man = code & 0x3
    return math.ldexp(1.0 + man / 4.0, exp - 48)


def _independent_cann_decode_block(payload_row: torch.Tensor, meta_val: int) -> torch.Tensor:
    """Independent scalar CANN-spec HiF4 block decoder for bit-level verification."""
    l1_code = meta_val & 0xFF
    if l1_code == 0xFF:
        return torch.full((64,), float("nan"), dtype=torch.float32)
    s_l1 = _e6m2_scale_exact(l1_code)
    l2_bits = (meta_val >> 8) & 0xFF
    l3_bits = (meta_val >> 16) & 0xFFFF
    out = torch.empty(64, dtype=torch.float32)
    raw = payload_row.cpu().tolist()
    for i in range(64):
        byte = raw[i // 2]
        nib = (byte & 0xF) if (i % 2 == 0) else ((byte >> 4) & 0xF)
        sign = -1.0 if (nib & 0x8) else 1.0
        mag = nib & 0x7
        e2 = (l2_bits >> (i // 8)) & 0x1
        e3 = (l3_bits >> (i // 4)) & 0x1
        scale = math.ldexp(s_l1, -(e2 + e3))
        out[i] = 0.0 if mag == 0 else sign * scale * (mag / 4.0)
    return out


def _cos_and_rel_rmse(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(bf.norm().item())
    rel_rmse = float((af - bf).norm().item() / max(denom, 1e-12))
    cos = float(torch.dot(af, bf).item() / max(float(af.norm().item()) * denom, 1e-30))
    return cos, rel_rmse


def _unpack_q(res: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(res, "payload") and hasattr(res, "meta"):
        return res.payload, res.meta
    if isinstance(res, (tuple, list)) and len(res) >= 2:
        return res[0], res[1]
    raise TypeError(f"Unexpected quantized return object: {type(res)}")


def _make_config(**overrides: Any) -> HiF4Config:
    sig = inspect.signature(HiF4Config)
    kwargs: Dict[str, Any] = {}
    alias_map = {
        "gemm_backend": ("gemm_mode", "gemm_backend", "backend", "gemm_path", "path", "kernel"),
        "round_mode": ("round_mode", "round_mode_fwd", "rounding", "fwd_round_mode"),
        "stochastic_rounding": ("stochastic_rounding", "sr", "grad_sr"),
        "weight_2d": ("weight_2d",),
        "rht_wgrad": ("rht_wgrad", "wgrad_rht"),
    }
    for k, v in overrides.items():
        if k in sig.parameters:
            kwargs[k] = v
        elif k in alias_map:
            for cand in alias_map[k]:
                if cand in sig.parameters:
                    kwargs[cand] = v
                    break
    return HiF4Config(**kwargs)


def _call_quantize(x: torch.Tensor, round_mode: str = "rtn", seed: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    sig = inspect.signature(hif4_quantize)
    kwargs: Dict[str, Any] = {}
    if "round_mode" in sig.parameters:
        kwargs["round_mode"] = round_mode
    elif "stochastic_rounding" in sig.parameters:
        kwargs["stochastic_rounding"] = (round_mode == "sr")
    elif "sr" in sig.parameters:
        kwargs["sr"] = (round_mode == "sr")
    if seed is not None:
        for sk in ("seed", "rng_seed", "philox_seed"):
            if sk in sig.parameters:
                kwargs[sk] = seed
                break
    return _unpack_q(hif4_quantize(x, **kwargs))


def _call_dequantize(
    payload: torch.Tensor,
    meta: torch.Tensor,
    cols: Optional[int] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    sig = inspect.signature(hif4_dequantize)
    kwargs: Dict[str, Any] = {}
    if cols is not None:
        for ck in ("cols", "orig_cols", "k", "K", "out_cols"):
            if ck in sig.parameters:
                kwargs[ck] = cols
                break
    for dk in ("dtype", "out_dtype"):
        if dk in sig.parameters:
            kwargs[dk] = dtype
            break
    out = hif4_dequantize(payload, meta, **kwargs)
    if cols is not None and out.shape[-1] != cols:
        out = out[..., :cols]
    return out


def _call_ref_quantize_dequantize(x: torch.Tensor, round_mode: str = "rtn", seed: Optional[int] = None) -> torch.Tensor:
    if hasattr(hif4_ref, "hif4_quantize_dequantize_1d"):
        kw: Dict[str, Any] = {"round_mode": round_mode}
        if seed is not None:
            kw["seed"] = seed
        return hif4_ref.hif4_quantize_dequantize_1d(x, **kw)
    if hasattr(hif4_ref, "quantize_dequantize"):
        sig = inspect.signature(hif4_ref.quantize_dequantize)
        kw = {}
        if "round_mode" in sig.parameters:
            kw["round_mode"] = round_mode
        elif "stochastic_rounding" in sig.parameters:
            kw["stochastic_rounding"] = (round_mode == "sr")
        if seed is not None and "seed" in sig.parameters:
            kw["seed"] = seed
        return hif4_ref.quantize_dequantize(x, **kw)
    q_fn = getattr(hif4_ref, "hif4_quantize_1d", None) or getattr(hif4_ref, "hif4_quantize_ref", None) or getattr(hif4_ref, "quantize")
    dq_fn = getattr(hif4_ref, "hif4_dequantize_1d", None) or getattr(hif4_ref, "hif4_dequantize_ref", None) or getattr(hif4_ref, "dequantize")
    q_sig = inspect.signature(q_fn)
    q_kw = {}
    if "round_mode" in q_sig.parameters:
        q_kw["round_mode"] = round_mode
    elif "stochastic_rounding" in q_sig.parameters:
        q_kw["stochastic_rounding"] = (round_mode == "sr")
    if seed is not None and "seed" in q_sig.parameters:
        q_kw["seed"] = seed
    p, m = _unpack_q(q_fn(x, **q_kw))
    dq_sig = inspect.signature(dq_fn)
    dq_kw: Dict[str, Any] = {}
    for ck in ("cols", "orig_cols", "out_cols"):
        if ck in dq_sig.parameters:
            dq_kw[ck] = x.shape[-1]
            break
    for dk in ("dtype", "out_dtype"):
        if dk in dq_sig.parameters:
            dq_kw[dk] = x.dtype
            break
    out = dq_fn(p, m, **dq_kw)
    return out[..., : x.shape[-1]]


def _call_ref_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    round_mode: str = "rtn",
) -> torch.Tensor:
    for name in ("hif4_linear_ref", "linear", "hif4_linear", "ref_linear"):
        fn = getattr(hif4_ref, name, None)
        if fn is not None:
            sig = inspect.signature(fn)
            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = bias
            if "round_mode" in sig.parameters:
                kw["round_mode"] = round_mode
            if len(sig.parameters) >= 2:
                res = fn(x, w, **kw) if "bias" in kw else (fn(x, w, bias) if bias is not None else fn(x, w))
                return res
    # Fallback composed strictly from reference quantize/dequantize
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    x_q = _call_ref_quantize_dequantize(x2d, round_mode=round_mode).float()
    w_q = _call_ref_quantize_dequantize(w, round_mode=round_mode).float()
    y = F.linear(x_q, w_q, bias.float() if bias is not None else None).to(x.dtype)
    return y.reshape(*orig_shape[:-1], w.shape[0])


def _call_hif4_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> torch.Tensor:
    sig = inspect.signature(hif4_linear)
    kw: Dict[str, Any] = {}
    if "bias" in sig.parameters:
        kw["bias"] = bias
    cfg = _make_config(gemm_backend=backend)
    for ck in ("config", "cfg"):
        if ck in sig.parameters:
            kw[ck] = cfg
            break
    for bk in ("gemm_backend", "backend", "gemm_path", "path"):
        if bk in sig.parameters:
            kw[bk] = backend
            break
    if "bias" not in kw and bias is not None:
        return hif4_linear(x, w, bias, **kw)
    return hif4_linear(x, w, **kw)


def _call_hif4_matmul(a: torch.Tensor, b: torch.Tensor, backend: str = "auto") -> torch.Tensor:
    sig = inspect.signature(hif4_matmul)
    kw: Dict[str, Any] = {}
    cfg = _make_config(gemm_backend=backend)
    for ck in ("config", "cfg"):
        if ck in sig.parameters:
            kw[ck] = cfg
            break
    for bk in ("gemm_mode", "gemm_backend", "backend", "gemm_path", "path"):
        if bk in sig.parameters:
            kw[bk] = backend
            break
    return hif4_matmul(a, b, **kw)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA GPU not available")
    return torch.device("cuda:0")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestHiF4FormatAndQuant(unittest.TestCase):
    """§2 CANN HiF4 format invariants: E6M2, S1P2, E1_8, E1_16, padding, and SR unbiasedness."""

    def test_e6m2_boundary_nan_zero_and_tiny_scale(self) -> None:
        dev = _require_cuda()

        # 1) Exhaustive E6M2 codebook decode check (0x00 .. 0xFE) + 0xFF NaN
        codes = torch.arange(256, dtype=torch.int64, device=dev).to(torch.uint32)
        payload = torch.zeros((256, 1, 32), dtype=torch.uint8, device=dev)
        # Index 0 = S1P2 +1.0 (nibble 0x4); index 1 = -1.75 (nibble 0xF -> byte 0xF4)
        payload[:, 0, 0] = 0xF4
        meta = codes.unsqueeze(1)  # L1 = code, E1_8 = 0, E1_16 = 0

        dq = _call_dequantize(payload, meta, cols=64, dtype=torch.float32).cpu()
        for c in range(255):
            expected_l1 = _e6m2_scale_exact(c)
            self.assertLessEqual(
                abs(float(dq[c, 0].item()) - expected_l1),
                1e-6 * max(1.0, expected_l1),
                f"E6M2 code 0x{c:02x} index 0 mismatch: got {dq[c, 0].item()}, expected {expected_l1}",
            )
            self.assertLessEqual(
                abs(float(dq[c, 1].item()) - (-1.75 * expected_l1)),
                1e-6 * max(1.0, expected_l1),
                f"E6M2 code 0x{c:02x} index 1 mismatch",
            )
            self.assertTrue((dq[c, 2:] == 0.0).all(), f"Non-zero tail for code 0x{c:02x}")

        # Specific boundary codes: 0x00 -> 2^-48, 0xFE -> 49152.0, 0xFF -> all NaN
        self.assertEqual(float(dq[0x00, 0].item()), math.ldexp(1.0, -48))
        self.assertEqual(float(dq[0xFE, 0].item()), 49152.0)
        self.assertTrue(torch.isnan(dq[0xFF]).all(), "L1=0xFF must decode entire 64-block to NaN")

        # 2) Zero-block, tiny-scale (<= 2^-48), overflow saturation (0xFE), and NaN propagation on encode
        tiny = math.ldexp(1.0, -48)
        x_cases = torch.zeros((4, 64), dtype=torch.float32, device=dev)
        # Row 0: exact zero block -> L1=0x00, all payload 0
        # Row 1: tiny non-zero block with amax = 1.5 * 2^-48 -> L1 must remain 0x00 (no clamp up to 0x01)
        x_cases[1, 0] = 1.0 * tiny
        x_cases[1, 1] = -1.5 * tiny
        # Row 2: finite overflow > 1.75 * 49152.0 -> L1 saturates to 0xFE (NOT 0xFF)
        x_cases[2, 0] = 200000.0
        x_cases[2, 1] = -200000.0
        # Row 3: NaN element -> L1 must be 0xFF
        x_cases[3, 5] = float("nan")
        x_cases[3, 0] = 1.0

        p_c, m_c = _call_quantize(x_cases, round_mode="rtn")
        dq_c = _call_dequantize(p_c, m_c, cols=64, dtype=torch.float32).cpu()
        m_cpu = m_c.cpu()

        self.assertEqual(int(m_cpu[0, 0].item()) & 0xFF, 0x00)
        self.assertTrue((p_c[0].cpu() == 0).all())
        self.assertTrue((dq_c[0] == 0.0).all())

        self.assertEqual(int(m_cpu[1, 0].item()) & 0xFF, 0x00)
        self.assertLessEqual(abs(float(dq_c[1, 0].item()) - 1.0 * tiny), 1e-18)
        self.assertLessEqual(abs(float(dq_c[1, 1].item()) - (-1.5 * tiny)), 1e-18)

        self.assertEqual(int(m_cpu[2, 0].item()) & 0xFF, 0xFE)
        self.assertTrue(torch.isfinite(dq_c[2]).all())
        self.assertEqual(float(dq_c[2, 0].item()), 1.75 * 49152.0)
        self.assertEqual(float(dq_c[2, 1].item()), -1.75 * 49152.0)

        self.assertEqual(int(m_cpu[3, 0].item()) & 0xFF, 0xFF)
        self.assertTrue(torch.isnan(dq_c[3]).all())

    def test_s1p2_e1_8_e1_16_roundtrip_bit_fidelity(self) -> None:
        dev = _require_cuda()

        # 1) All 16 S1P2 nibbles in both low and high nibble positions at unit scale (L1 = 0xC0 -> E=48, M=0 -> 1.0)
        expected_vals = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75,
                         0.0, -0.25, -0.50, -0.75, -1.00, -1.25, -1.50, -1.75]
        payload = torch.zeros((1, 1, 32), dtype=torch.uint8, device=dev)
        for idx in range(16):
            # Pack idx at even position 2*idx (low nibble) and 15-idx at odd position 2*idx+1 (high nibble)
            payload[0, 0, idx] = (idx & 0xF) | (((15 - idx) & 0xF) << 4)
        meta = torch.tensor([[0x000000C0]], dtype=torch.int64, device=dev).to(torch.uint32)
        dq = _call_dequantize(payload, meta, cols=64, dtype=torch.float32).cpu()
        for idx in range(16):
            self.assertEqual(float(dq[0, 2 * idx].item()), expected_vals[idx])
            self.assertEqual(float(dq[0, 2 * idx + 1].item()), expected_vals[15 - idx])

        # 2) Exact hierarchical E1_8 and E1_16 activation + roundtrip fidelity (max_abs_diff <= 1e-6)
        # Set block amax = 1.75 -> L1 = 0x30 (S_L1 = 1.0).
        # Group 0 (0..7): peak 1.75 -> e2[0]=0; sub4[0]=1.75 -> e3[0]=0; sub4[1]=0.75 (<=0.875) -> e3[1]=1
        # Group 1 (8..15): peak 0.75 (<=0.875) -> e2[1]=1 (S2=0.5); sub4[2]=0.75 -> e3[2]=0; sub4[3]=0.375 (<=0.4375) -> e3[3]=1 (Delta=0.25)
        x = torch.zeros((1, 64), dtype=torch.float32, device=dev)
        x[0, 0] = 1.75
        x[0, 4] = -0.75       # e2=0, e3=1 -> Delta=0.5, -0.75 = -1.5 * 0.5 (exact S1P2!)
        x[0, 8] = 0.75        # e2=1, e3=0 -> Delta=0.5, 0.75 = 1.5 * 0.5 (exact S1P2!)
        x[0, 12] = -0.375     # e2=1, e3=1 -> Delta=0.25, -0.375 = -1.5 * 0.25 (exact S1P2!)
        x[0, 13] = 0.0625     # e2=1, e3=1 -> Delta=0.25, 0.0625 = 0.25 * 0.25 (exact S1P2!)

        p, m = _call_quantize(x, round_mode="rtn")
        dq_x = _call_dequantize(p, m, cols=64, dtype=torch.float32)
        max_diff = float((dq_x - x).abs().max().item())
        self.assertLessEqual(max_diff, 1e-6, f"Exact hierarchical point max_abs_diff={max_diff}")

        # Verify scalar CANN independent decoder agrees bit-for-bit on random non-64-aligned inputs
        g = torch.Generator(device=dev).manual_seed(20261211)
        for rows, cols in ((1, 64), (7, 37), (19, 100), (64, 256)):
            xr = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.float32) * 3.0
            pr, mr = _call_quantize(xr, round_mode="rtn")
            dqr = _call_dequantize(pr, mr, cols=cols, dtype=torch.float32).cpu()
            ref_dq = _call_ref_quantize_dequantize(xr, round_mode="rtn").cpu()
            diff_ref = float((dqr - ref_dq).abs().max().item())
            self.assertLessEqual(diff_ref, 1e-6, f"Shape ({rows},{cols}) CUDA vs reference max_abs_diff={diff_ref}")

            # Independent bit-level decode of packed (pr, mr)
            pr_cpu, mr_cpu = pr.cpu(), mr.cpu()
            indep = torch.cat(
                [
                    torch.cat([_independent_cann_decode_block(pr_cpu[r, b], int(mr_cpu[r, b].item())) for b in range(pr_cpu.shape[1])])
                    for r in range(rows)
                ]
            ).reshape(rows, -1)[:, :cols]
            diff_indep = float((dqr - indep).abs().max().item())
            self.assertLessEqual(diff_indep, 1e-6, f"Shape ({rows},{cols}) CUDA vs independent bit-decoder diff={diff_indep}")

    def test_padding_exclusion_on_non_64_aligned(self) -> None:
        dev = _require_cuda()
        # Cols = 65 -> 2 blocks (block 0: 0..63, block 1: index 64 only; 65..127 are padding)
        x = torch.randn((4, 65), device=dev, dtype=torch.float32)
        p, m = _call_quantize(x, round_mode="rtn")
        self.assertEqual(p.shape, (4, 2, 32))
        self.assertEqual(m.shape, (4, 2))
        dq = _call_dequantize(p, m, cols=65, dtype=torch.float32)
        self.assertEqual(dq.shape, (4, 65))
        ref_dq = _call_ref_quantize_dequantize(x, round_mode="rtn")
        self.assertLessEqual(float((dq - ref_dq).abs().max().item()), 1e-6)
        # Padding positions in block 1 (indices 1..63 of block 1 -> byte 0 high nibble, bytes 1..31) must be zero
        p1 = p[:, 1, :].cpu()
        self.assertTrue(((p1[:, 0] >> 4) == 0).all())
        self.assertTrue((p1[:, 1:] == 0).all())

    def test_stochastic_rounding_unbiased_1_over_k_decay(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(20261211)
        # Uniform in [-1.5, 1.5] with explicit +/-1.75 corners so L1=1.0 and zero clipping bias
        x = (torch.rand((32, 64), generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 1.6
        x[:, 0] = 1.75
        x[:, 1] = -1.75

        # Sanity check that two SR draws with different seeds are genuinely stochastic
        p_a, m_a = _call_quantize(x, round_mode="sr", seed=101)
        p_b, m_b = _call_quantize(x, round_mode="sr", seed=202)
        dq_a = _call_dequantize(p_a, m_a, cols=64, dtype=torch.float32)
        dq_b = _call_dequantize(p_b, m_b, cols=64, dtype=torch.float32)
        self.assertGreater(float((dq_a - dq_b).abs().max().item()), 0.0, "SR draws with distinct seeds must differ")

        k_list = [1, 4, 16, 64, 256]
        mse_by_k: List[float] = []
        trial_seed = 1000
        for k in k_list:
            acc = torch.zeros_like(x)
            for _ in range(k):
                trial_seed += 1
                p, m = _call_quantize(x, round_mode="sr", seed=trial_seed)
                acc += _call_dequantize(p, m, cols=64, dtype=torch.float32)
            mse_k = float((acc / float(k) - x).pow(2).mean().item())
            mse_by_k.append(mse_k)

        slope = float(np.polyfit(np.log(k_list), np.log(mse_by_k), 1)[0])
        self.assertGreaterEqual(slope, -1.15, f"SR 1/K slope {slope:.4f} < -1.15 (mses={mse_by_k})")
        self.assertLessEqual(slope, -0.85, f"SR 1/K slope {slope:.4f} > -0.85 (mses={mse_by_k})")


class TestHiF4GemmAndLinear(unittest.TestCase):
    """§3 SM120 Path A (`s4_karatsuba`), Path B (`bf16_tc`), `HiF4Linear`, 3D `[T,1,H]`, and `hif4_matmul`."""

    VLA_AND_EDGE_SHAPES: List[Tuple[str, int, int, int]] = [
        ("edge_non64", 37, 80, 100),
        ("action_fc1", 40, 1024, 4096),
        ("lm_qkv", 968, 2048, 2560),
        ("lm_o_proj", 968, 2048, 2048),
        ("lm_fc1", 968, 2048, 22016),
        ("lm_fc2", 968, 11008, 2048),
        ("vit_qkv", 2592, 1280, 3840),
        ("vit_fc1", 2592, 1280, 6912),
        ("vit_fc2", 2592, 3456, 1280),
        ("square_4096", 4096, 4096, 4096),
    ]

    def _run_fwd_bwd_parity(self, name: str, M: int, K: int, N: int, backend: str) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(20261211 + M + K + N)
        # Scale by 1/sqrt(K) for realistic activation/weight/grad magnitudes
        x = (torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)).requires_grad_(True)
        b = (torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

        y = _call_hif4_linear(x, w, bias=b, backend=backend)
        self.assertEqual(y.shape, (M, N))
        self.assertTrue(torch.isfinite(y).all(), f"{name}/{backend}: non-finite Y")
        dx, dw, db = torch.autograd.grad(y, (x, w, b), grad_outputs=dy)
        for tname, ten in (("dX", dx), ("dW", dw), ("db", db)):
            self.assertTrue(torch.isfinite(ten).all(), f"{name}/{backend}: non-finite {tname}")

        # Reference HiF4 GEMM parity (matching output BF16 dtype of hif4_linear)
        with torch.no_grad():
            y_ref = _call_ref_linear(x.detach(), w.detach(), bias=b.detach(), round_mode="rtn")
            dx_ref = _call_ref_linear(dy, w.detach().t().contiguous(), bias=None, round_mode="rtn")
            dw_ref = _call_ref_linear(dy.t().contiguous(), x.detach().t().contiguous(), bias=None, round_mode="rtn")
            db_ref = dy.float().sum(dim=0).to(b.dtype)

        for label, got, ref in (("Y", y, y_ref), ("dX", dx, dx_ref), ("dW", dw, dw_ref), ("db", db, db_ref)):
            cos, rel = _cos_and_rel_rmse(got, ref)
            self.assertGreaterEqual(cos, 0.9999, f"{name}/{backend}/{label}: cos={cos:.6f} < 0.9999")
            self.assertLessEqual(rel, 1e-3, f"{name}/{backend}/{label}: rel_rmse={rel:.3e} > 1e-3")

        del x, w, b, dy, y, dx, dw, db, y_ref, dx_ref, dw_ref, db_ref
        _cleanup_cuda()

    def test_vla_and_edge_shapes_both_backends(self) -> None:
        for backend in ("s4_karatsuba", "bf16_tc", "auto"):
            for name, M, K, N in self.VLA_AND_EDGE_SHAPES:
                with self.subTest(backend=backend, shape=name):
                    self._run_fwd_bwd_parity(name, M, K, N, backend=backend)

    def test_hif4_linear_module_3d_t1h_and_weight_cache(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(77)

        for backend in ("s4_karatsuba", "bf16_tc"):
            for T, H_in, H_out in ((37, 80, 100), (128, 2048, 2560)):
                cfg = _make_config(gemm_backend=backend)
                mod = HiF4Linear(H_in, H_out, bias=True, config=cfg).to(device=dev, dtype=torch.bfloat16)
                x3d = torch.randn((T, 1, H_in), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
                y3d = mod(x3d)
                self.assertEqual(y3d.shape, (T, 1, H_out))
                dy3d = torch.randn_like(y3d) / math.sqrt(H_out)
                y3d.backward(dy3d)
                self.assertIsNotNone(x3d.grad)
                self.assertEqual(x3d.grad.shape, (T, 1, H_in))
                self.assertIsNotNone(mod.weight.grad)
                self.assertIsNotNone(mod.bias.grad)

                with torch.no_grad():
                    y_ref = _call_ref_linear(x3d.detach(), mod.weight.detach(), bias=mod.bias.detach(), round_mode="rtn")
                cos, rel = _cos_and_rel_rmse(y3d, y_ref)
                self.assertGreaterEqual(cos, 0.9999, f"HiF4Linear 3D ({T},1,{H_in})/{backend}: cos={cos:.6f}")
                self.assertLessEqual(rel, 1e-3, f"HiF4Linear 3D ({T},1,{H_in})/{backend}: rel={rel:.3e}")

        # Microbatch weight caching equivalence (if `is_first_microbatch` attribute exists)
        mod_c = HiF4Linear(128, 256, bias=False, config=_make_config(gemm_backend="auto")).to(device=dev, dtype=torch.bfloat16)
        if hasattr(mod_c, "is_first_microbatch"):
            x1 = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
            x2 = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
            mod_c.is_first_microbatch = True
            y1 = mod_c(x1)
            mod_c.is_first_microbatch = False
            y2 = mod_c(x2)
            mod_c.is_first_microbatch = None
            y2_nocache = mod_c(x2)
            cos, rel = _cos_and_rel_rmse(y2, y2_nocache)
            self.assertGreaterEqual(cos, 0.99999)
            self.assertLessEqual(rel, 1e-4)
            _ = y1

    def test_batched_hif4_matmul(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(99)
        # 4D attention-like batched matmuls: MoT GQA head_dim=128 and ViT head_dim=80 (non-64!)
        cases = (
            ("mot_qk", (2, 16, 128, 128), (2, 16, 128, 128)),
            ("vit_qk_non64", (4, 16, 65, 80), (4, 16, 80, 65)),
            ("3d_batch", (5, 73, 100), (5, 100, 50)),
        )
        for name, sa, sb in cases:
            a = torch.randn(sa, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            b = torch.randn(sb, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            out = _call_hif4_matmul(a, b, backend="auto")
            expected_shape = (*sa[:-1], sb[-1])
            self.assertEqual(out.shape, expected_shape, f"{name}: wrong shape {out.shape}")
            self.assertTrue(torch.isfinite(out).all())

            # Reference: quantize A along last dim and B^T along last dim of A (col-wise of B)
            a_q = _call_ref_quantize_dequantize(a.reshape(-1, sa[-1])).reshape(sa).float()
            b_t = b.transpose(-1, -2).contiguous()
            b_q = _call_ref_quantize_dequantize(b_t.reshape(-1, b_t.shape[-1])).reshape(b_t.shape).transpose(-1, -2).float()
            ref = torch.matmul(a_q, b_q).to(out.dtype)
            cos, rel = _cos_and_rel_rmse(out, ref)
            self.assertGreaterEqual(cos, 0.9999, f"hif4_matmul {name}: cos={cos:.6f}")
            self.assertLessEqual(rel, 1e-3, f"hif4_matmul {name}: rel={rel:.3e}")


class TestHiF4FusedOps(unittest.TestCase):
    """§3.1 Fused Norm/Activation + HiF4 forward fidelity and autograd backward gradient checks."""

    def _ref_rmsnorm(self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, keep_fp32: bool = False) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = xf * inv_rms * weight.float()
        return out if keep_fp32 else out.to(x.dtype)

    def _ref_layernorm(
        self, x: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float = 1e-5, keep_fp32: bool = False
    ) -> torch.Tensor:
        out = F.layer_norm(
            x.float(),
            (x.shape[-1],),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            eps=eps,
        )
        return out if keep_fp32 else out.to(x.dtype)

    def test_fused_forward_fidelity_against_unfused_cann_ref(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(314159)

        for rows, cols in ((37, 80), (968, 2048)):
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16)
            w = torch.randn((cols,), generator=g, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
            b = torch.randn((cols,), generator=g, device=dev, dtype=torch.bfloat16) * 0.1

            # 1) RMSNorm + HiF4
            p_rms, m_rms = _unpack_q(hif4_rmsnorm_quant(x, w, 1e-6))
            dq_rms = _call_dequantize(p_rms, m_rms, cols=cols, dtype=torch.float32)
            ref_rms = _call_ref_quantize_dequantize(self._ref_rmsnorm(x, w, 1e-6, keep_fp32=True), round_mode="rtn")
            cos, rel = _cos_and_rel_rmse(dq_rms, ref_rms)
            self.assertGreaterEqual(cos, 0.9999, f"RMSNorm+HiF4 ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"RMSNorm+HiF4 ({rows},{cols}): rel={rel:.3e}")

            # 2) LayerNorm + HiF4
            p_ln, m_ln = _unpack_q(hif4_layernorm_quant(x, w, b, 1e-5))
            dq_ln = _call_dequantize(p_ln, m_ln, cols=cols, dtype=torch.float32)
            ref_ln = _call_ref_quantize_dequantize(self._ref_layernorm(x, w, b, 1e-5, keep_fp32=True), round_mode="rtn")
            cos, rel = _cos_and_rel_rmse(dq_ln, ref_ln)
            self.assertGreaterEqual(cos, 0.9999, f"LayerNorm+HiF4 ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"LayerNorm+HiF4 ({rows},{cols}): rel={rel:.3e}")

            # 3) SiLU + HiF4
            p_silu, m_silu = _unpack_q(hif4_silu_quant(x))
            dq_silu = _call_dequantize(p_silu, m_silu, cols=cols, dtype=torch.float32)
            ref_silu = _call_ref_quantize_dequantize(F.silu(x.float()), round_mode="rtn")
            cos, rel = _cos_and_rel_rmse(dq_silu, ref_silu)
            self.assertGreaterEqual(cos, 0.9999, f"SiLU+HiF4 ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"SiLU+HiF4 ({rows},{cols}): rel={rel:.3e}")

            # 4) SwiGLU + HiF4 (2*cols -> cols)
            x2 = torch.randn((rows, 2 * cols), generator=g, device=dev, dtype=torch.bfloat16)
            p_sw, m_sw = _unpack_q(hif4_swiglu_quant(x2))
            dq_sw = _call_dequantize(p_sw, m_sw, cols=cols, dtype=torch.float32)
            gate, up = x2.float().chunk(2, dim=-1)
            ref_sw = _call_ref_quantize_dequantize(F.silu(gate) * up, round_mode="rtn")
            cos, rel = _cos_and_rel_rmse(dq_sw, ref_sw)
            self.assertGreaterEqual(cos, 0.9999, f"SwiGLU+HiF4 ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"SwiGLU+HiF4 ({rows},{cols}): rel={rel:.3e}")

            # 5) GELU + HiF4
            gelu_sig = inspect.signature(hif4_gelu_quant)
            approx = "none"
            for ak in ("approximate", "tanh"):
                if ak in gelu_sig.parameters:
                    default_v = gelu_sig.parameters[ak].default
                    if default_v is True or default_v == "tanh":
                        approx = "tanh"
            p_ge, m_ge = _unpack_q(hif4_gelu_quant(x))
            dq_ge = _call_dequantize(p_ge, m_ge, cols=cols, dtype=torch.float32)
            ref_ge = _call_ref_quantize_dequantize(F.gelu(x.float(), approximate=approx), round_mode="rtn")
            cos, rel = _cos_and_rel_rmse(dq_ge, ref_ge)
            self.assertGreaterEqual(cos, 0.9999, f"GELU+HiF4 ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"GELU+HiF4 ({rows},{cols}): rel={rel:.3e}")

    def test_fused_ops_backward_autograd_gradients(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(271828)
        nn_mod = getattr(hif4_ops, "nn", None)

        def _resolve(name: str) -> Any:
            return getattr(hif4_ops, name, None) or (getattr(nn_mod, name, None) if nn_mod is not None else None)

        rows, cols = 64, 256
        out_cols = 128

        # Discover autograd wrappers specified in SPEC.md §3.1
        rms_lin_cls = _resolve("HiF4RMSNormLinear")
        ln_cls = _resolve("HiF4LayerNorm")
        silu_cls = _resolve("HiF4SiLU")
        swiglu_cls = _resolve("HiF4SwiGLU")
        gelu_cls = _resolve("HiF4GELU")

        found_any = any(c is not None for c in (rms_lin_cls, ln_cls, silu_cls, swiglu_cls, gelu_cls))
        self.assertTrue(
            found_any,
            "Expected fused autograd wrappers (HiF4RMSNormLinear, HiF4SwiGLU, HiF4LayerNorm, HiF4SiLU, HiF4GELU) in hif4_ops or hif4_ops.nn",
        )

        # 1) HiF4RMSNormLinear backward vs PyTorch BF16/FP32 RMSNorm + Linear
        if rms_lin_cls is not None:
            mod = rms_lin_cls(cols, out_cols, bias=True).to(device=dev, dtype=torch.bfloat16)
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn((rows, out_cols), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(out_cols)
            y = mod(x)
            y.backward(dy)
            self.assertIsNotNone(x.grad)

            # Find norm weight parameter (layer_norm_weight / norm_weight / weight_norm)
            norm_w = None
            for pname in ("layer_norm_weight", "norm_weight", "rms_weight"):
                if hasattr(mod, pname):
                    norm_w = getattr(mod, pname)
                    break
            lin_w = getattr(mod, "weight", None)
            lin_b = getattr(mod, "bias", None)

            xr = x.detach().float().requires_grad_(True)
            nwr = (norm_w.detach().float() if norm_w is not None else torch.ones(cols, device=dev)).requires_grad_(True)
            lwr = lin_w.detach().float().requires_grad_(True)
            lbr = lin_b.detach().float().requires_grad_(True) if lin_b is not None else None
            yr = F.linear(self._ref_rmsnorm(xr, nwr, 1e-6), lwr, lbr)
            yr.backward(dy.float())

            cos_y_fp32, _ = _cos_and_rel_rmse(y, yr)
            cos_dx, _ = _cos_and_rel_rmse(x.grad, xr.grad)
            with torch.no_grad():
                y_hif4_ref = _call_ref_linear(self._ref_rmsnorm(xr.detach(), nwr.detach(), 1e-6), lwr.detach(), bias=lbr.detach() if lbr is not None else None)
            cos_y_ref, rel_y_ref = _cos_and_rel_rmse(y, y_hif4_ref)
            self.assertGreaterEqual(cos_y_ref, 0.9999, f"HiF4RMSNormLinear fwd vs CANN ref cos={cos_y_ref:.6f}")
            self.assertLessEqual(rel_y_ref, 2e-3, f"HiF4RMSNormLinear fwd vs CANN ref rel={rel_y_ref:.3e}")
            self.assertGreaterEqual(cos_y_fp32, 0.99, f"HiF4RMSNormLinear fwd vs FP32 cos={cos_y_fp32:.6f}")
            self.assertGreaterEqual(cos_dx, 0.99, f"HiF4RMSNormLinear dX cos={cos_dx:.6f}")
            if norm_w is not None and norm_w.grad is not None:
                cos_nw, _ = _cos_and_rel_rmse(norm_w.grad, nwr.grad)
                self.assertGreaterEqual(cos_nw, 0.99, f"HiF4RMSNormLinear d_norm_w cos={cos_nw:.6f}")
            if lin_w is not None and lin_w.grad is not None:
                cos_dw, _ = _cos_and_rel_rmse(lin_w.grad, lwr.grad)
                self.assertGreaterEqual(cos_dw, 0.99, f"HiF4RMSNormLinear dW cos={cos_dw:.6f}")

        # 2) HiF4LayerNorm backward
        if ln_cls is not None:
            ln_mod = ln_cls(cols).to(device=dev, dtype=torch.bfloat16)
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            y = ln_mod(x)
            y.backward(dy)
            xr = x.detach().float().requires_grad_(True)
            wr = ln_mod.weight.detach().float().requires_grad_(True) if getattr(ln_mod, "weight", None) is not None else None
            br = ln_mod.bias.detach().float().requires_grad_(True) if getattr(ln_mod, "bias", None) is not None else None
            yr = self._ref_layernorm(xr, wr, br, 1e-5)
            yr.backward(dy.float())
            cos_dx, _ = _cos_and_rel_rmse(x.grad, xr.grad)
            self.assertGreaterEqual(cos_dx, 0.998, f"HiF4LayerNorm dX cos={cos_dx:.6f}")
            if wr is not None and ln_mod.weight.grad is not None:
                cos_dw, _ = _cos_and_rel_rmse(ln_mod.weight.grad, wr.grad)
                self.assertGreaterEqual(cos_dw, 0.998, f"HiF4LayerNorm d_gamma cos={cos_dw:.6f}")

        # 3) HiF4SwiGLU backward
        if swiglu_cls is not None:
            sw_mod = swiglu_cls().to(device=dev)
            x2 = torch.randn((rows, 2 * cols), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y = sw_mod(x2)
            dy = torch.randn_like(y)
            y.backward(dy)
            xr = x2.detach().float().requires_grad_(True)
            gate, up = xr.chunk(2, dim=-1)
            yr = F.silu(gate) * up
            yr.backward(dy.float())
            cos_dx, _ = _cos_and_rel_rmse(x2.grad, xr.grad)
            self.assertGreaterEqual(cos_dx, 0.998, f"HiF4SwiGLU dX cos={cos_dx:.6f}")

        # 4) HiF4SiLU backward
        if silu_cls is not None:
            s_mod = silu_cls().to(device=dev)
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y = s_mod(x)
            dy = torch.randn_like(y)
            y.backward(dy)
            xr = x.detach().float().requires_grad_(True)
            F.silu(xr).backward(dy.float())
            cos_dx, _ = _cos_and_rel_rmse(x.grad, xr.grad)
            self.assertGreaterEqual(cos_dx, 0.998, f"HiF4SiLU dX cos={cos_dx:.6f}")

        # 5) HiF4GELU backward
        if gelu_cls is not None:
            g_mod = gelu_cls().to(device=dev)
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y = g_mod(x)
            dy = torch.randn_like(y)
            y.backward(dy)
            xr = x.detach().float().requires_grad_(True)
            F.gelu(xr).backward(dy.float())
            cos_dx, _ = _cos_and_rel_rmse(x.grad, xr.grad)
            self.assertGreaterEqual(cos_dx, 0.998, f"HiF4GELU dX cos={cos_dx:.6f}")


class TestHiF4CompoundFusion(unittest.TestCase):
    """Holistic SM120 compound operator fusion: Norm/Act+HiF4+GEMM and GEMM+Act epilogue."""

    @staticmethod
    def _resolve_op(name: str) -> Any:
        nn_mod = getattr(hif4_ops, "nn", None)
        return getattr(hif4_ops, name, None) or (getattr(nn_mod, name, None) if nn_mod is not None else None)

    @staticmethod
    def _rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()

    def test_fused_rmsnorm_linear_fwd_bwd(self) -> None:
        dev = _require_cuda()
        fn = self._resolve_op("hif4_fused_rmsnorm_linear")
        cls = self._resolve_op("HiF4RMSNormLinear")
        self.assertIsNotNone(fn, "hif4_fused_rmsnorm_linear missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4101)
        cases = [
            ("edge_non64", 37, 80, 100),
            ("lm_qkv", 968, 2048, 2560),
        ]
        for name, M, K, N in cases:
            x = (torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            norm_w = (torch.randn((K,), generator=g, device=dev, dtype=torch.bfloat16) * 0.25 + 1.0).requires_grad_(True)
            w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)).requires_grad_(True)
            b = (torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
            dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

            sig = inspect.signature(fn)
            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = b
            if "eps" in sig.parameters:
                kw["eps"] = 1e-6
            y = fn(x, norm_w, w, **kw) if "bias" in kw else fn(x, norm_w, w, b)
            self.assertEqual(y.shape, (M, N))
            self.assertTrue(torch.isfinite(y).all(), f"{name}: non-finite Y")

            dx, dnw, dw, db = torch.autograd.grad(y, (x, norm_w, w, b), grad_outputs=dy)
            for lbl, ten in (("dX", dx), ("d_norm_w", dnw), ("dW", dw), ("db", db)):
                self.assertTrue(torch.isfinite(ten).all(), f"{name}: non-finite {lbl}")

            with torch.no_grad():
                x_norm_ref = self._rmsnorm_fp32(x.detach(), norm_w.detach(), 1e-6)
                y_hif4_ref = _call_ref_linear(x_norm_ref, w.detach(), bias=b.detach(), round_mode="rtn").to(y.dtype)
            cos_ref, rel_ref = _cos_and_rel_rmse(y, y_hif4_ref)
            self.assertGreaterEqual(cos_ref, 0.9999, f"hif4_fused_rmsnorm_linear {name} vs CANN ref cos={cos_ref:.6f}")
            self.assertLessEqual(rel_ref, 2e-3, f"hif4_fused_rmsnorm_linear {name} vs CANN ref rel={rel_ref:.3e}")

            xr = x.detach().float().requires_grad_(True)
            nwr = norm_w.detach().float().requires_grad_(True)
            wr = w.detach().float().requires_grad_(True)
            br = b.detach().float().requires_grad_(True)
            yr = F.linear(self._rmsnorm_fp32(xr, nwr, 1e-6), wr, br)
            dx_r, dnw_r, dw_r, db_r = torch.autograd.grad(yr, (xr, nwr, wr, br), grad_outputs=dy.float())
            for lbl, got, ref, tol in (
                ("dX", dx, dx_r, 0.985),
                ("d_norm_w", dnw, dnw_r, 0.985),
                ("dW", dw, dw_r, 0.985),
                ("db", db, db_r, 0.9999),
            ):
                cos_g, _ = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_g, tol, f"hif4_fused_rmsnorm_linear {name} {lbl} cos={cos_g:.6f} < {tol}")

            # Exact CANN-ref quantized backward parity
            with torch.no_grad():
                d_norm_ref = _call_ref_linear(dy, w.detach().t().contiguous()).float()
                dw_qref = _call_ref_linear(dy.t().contiguous(), x_norm_ref.to(x.dtype).t().contiguous()).to(dw.dtype)
            with torch.enable_grad():
                x_tmp = x.detach().float().requires_grad_(True)
                nw_tmp = norm_w.detach().float().requires_grad_(True)
                xn_tmp = self._rmsnorm_fp32(x_tmp, nw_tmp, 1e-6)
                dx_qref, dnw_qref = torch.autograd.grad(xn_tmp, (x_tmp, nw_tmp), grad_outputs=d_norm_ref)
            for lbl, got, ref in (("dX_qref", dx, dx_qref), ("d_norm_w_qref", dnw, dnw_qref), ("dW_qref", dw, dw_qref)):
                cos_q, rel_q = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_q, 0.9995, f"hif4_fused_rmsnorm_linear {name} {lbl} cos={cos_q:.6f}")
                self.assertLessEqual(rel_q, 5e-3, f"hif4_fused_rmsnorm_linear {name} {lbl} rel={rel_q:.3e}")

            del x, norm_w, w, b, dy, y, dx, dnw, dw, db, xr, nwr, wr, br, yr, dx_r, dnw_r, dw_r, db_r
            _cleanup_cuda()

        if cls is not None:
            mod = cls(80, 100, bias=True).to(device=dev, dtype=torch.bfloat16)
            x3d = torch.randn((37, 1, 80), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y3d = mod(x3d)
            self.assertEqual(y3d.shape, (37, 1, 100))
            y3d.backward(torch.randn_like(y3d) * 0.1)
            self.assertIsNotNone(x3d.grad)
            self.assertEqual(x3d.grad.shape, (37, 1, 80))

    def test_fused_swiglu_linear_fwd_bwd(self) -> None:
        dev = _require_cuda()
        fn = self._resolve_op("hif4_fused_swiglu_linear")
        cls = self._resolve_op("HiF4SwiGLULinear")
        self.assertIsNotNone(fn, "hif4_fused_swiglu_linear missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4102)
        cases = [
            ("edge_non64", 37, 80, 100),
            ("lm_fc2", 968, 11008, 2048),
        ]
        for name, M, K, N in cases:
            x2 = (torch.randn((M, 2 * K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)).requires_grad_(True)
            b = (torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
            dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

            sig = inspect.signature(fn)
            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = b
            y = fn(x2, w, **kw) if "bias" in kw else fn(x2, w, b)
            self.assertEqual(y.shape, (M, N))
            self.assertTrue(torch.isfinite(y).all(), f"{name}: non-finite Y")

            dx2, dw, db = torch.autograd.grad(y, (x2, w, b), grad_outputs=dy)
            for lbl, ten in (("dX2", dx2), ("dW", dw), ("db", db)):
                self.assertTrue(torch.isfinite(ten).all(), f"{name}: non-finite {lbl}")

            with torch.no_grad():
                gate, up = x2.detach().float().chunk(2, dim=-1)
                act_ref = F.silu(gate) * up
                y_hif4_ref = _call_ref_linear(act_ref, w.detach(), bias=b.detach(), round_mode="rtn").to(y.dtype)
            cos_ref, rel_ref = _cos_and_rel_rmse(y, y_hif4_ref)
            self.assertGreaterEqual(cos_ref, 0.9999, f"hif4_fused_swiglu_linear {name} vs CANN ref cos={cos_ref:.6f}")
            self.assertLessEqual(rel_ref, 2e-3, f"hif4_fused_swiglu_linear {name} vs CANN ref rel={rel_ref:.3e}")

            xr = x2.detach().float().requires_grad_(True)
            wr = w.detach().float().requires_grad_(True)
            br = b.detach().float().requires_grad_(True)
            gr, ur = xr.chunk(2, dim=-1)
            yr = F.linear(F.silu(gr) * ur, wr, br)
            dx_r, dw_r, db_r = torch.autograd.grad(yr, (xr, wr, br), grad_outputs=dy.float())
            for lbl, got, ref, tol in (
                ("dX2", dx2, dx_r, 0.985),
                ("dW", dw, dw_r, 0.985),
                ("db", db, db_r, 0.9999),
            ):
                cos_g, _ = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_g, tol, f"hif4_fused_swiglu_linear {name} {lbl} cos={cos_g:.6f} < {tol}")

            with torch.no_grad():
                d_act_ref = _call_ref_linear(dy, w.detach().t().contiguous()).float()
                dw_qref = _call_ref_linear(dy.t().contiguous(), act_ref.to(x2.dtype).t().contiguous()).to(dw.dtype)
            with torch.enable_grad():
                x_tmp = x2.detach().float().requires_grad_(True)
                gt, ut = x_tmp.chunk(2, dim=-1)
                (dx_qref,) = torch.autograd.grad(F.silu(gt) * ut, (x_tmp,), grad_outputs=d_act_ref)
            for lbl, got, ref in (("dX2_qref", dx2, dx_qref), ("dW_qref", dw, dw_qref)):
                cos_q, rel_q = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_q, 0.9995, f"hif4_fused_swiglu_linear {name} {lbl} cos={cos_q:.6f}")
                self.assertLessEqual(rel_q, 5e-3, f"hif4_fused_swiglu_linear {name} {lbl} rel={rel_q:.3e}")

            del x2, w, b, dy, y, dx2, dw, db, xr, wr, br, yr, dx_r, dw_r, db_r
            _cleanup_cuda()

        if cls is not None:
            mod = cls(80, 100, bias=True).to(device=dev, dtype=torch.bfloat16)
            x3d = torch.randn((37, 1, 160), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y3d = mod(x3d)
            self.assertEqual(y3d.shape, (37, 1, 100))
            y3d.backward(torch.randn_like(y3d) * 0.1)
            self.assertIsNotNone(x3d.grad)

    def test_fused_gelu_linear_fwd_bwd(self) -> None:
        dev = _require_cuda()
        fn = self._resolve_op("hif4_fused_gelu_linear")
        cls = self._resolve_op("HiF4GELULinear")
        self.assertIsNotNone(fn, "hif4_fused_gelu_linear missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4103)
        sig = inspect.signature(fn)
        approx = "none"
        for ak in ("approximate", "tanh"):
            if ak in sig.parameters:
                dv = sig.parameters[ak].default
                if dv is True or dv == "tanh":
                    approx = "tanh"

        cases = [
            ("edge_non64", 37, 80, 100),
            ("vit_fc2", 2592, 3456, 1280),
        ]
        for name, M, K, N in cases:
            x = (torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)).requires_grad_(True)
            b = (torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
            dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = b
            y = fn(x, w, **kw) if "bias" in kw else fn(x, w, b)
            self.assertEqual(y.shape, (M, N))
            self.assertTrue(torch.isfinite(y).all(), f"{name}: non-finite Y")

            dx, dw, db = torch.autograd.grad(y, (x, w, b), grad_outputs=dy)
            for lbl, ten in (("dX", dx), ("dW", dw), ("db", db)):
                self.assertTrue(torch.isfinite(ten).all(), f"{name}: non-finite {lbl}")

            with torch.no_grad():
                act_ref = F.gelu(x.detach().float(), approximate=approx)
                y_hif4_ref = _call_ref_linear(act_ref, w.detach(), bias=b.detach(), round_mode="rtn").to(y.dtype)
            cos_ref, rel_ref = _cos_and_rel_rmse(y, y_hif4_ref)
            self.assertGreaterEqual(cos_ref, 0.9999, f"hif4_fused_gelu_linear {name} vs CANN ref cos={cos_ref:.6f}")
            self.assertLessEqual(rel_ref, 2e-3, f"hif4_fused_gelu_linear {name} vs CANN ref rel={rel_ref:.3e}")

            xr = x.detach().float().requires_grad_(True)
            wr = w.detach().float().requires_grad_(True)
            br = b.detach().float().requires_grad_(True)
            yr = F.linear(F.gelu(xr, approximate=approx), wr, br)
            dx_r, dw_r, db_r = torch.autograd.grad(yr, (xr, wr, br), grad_outputs=dy.float())
            for lbl, got, ref, tol in (
                ("dX", dx, dx_r, 0.985),
                ("dW", dw, dw_r, 0.985),
                ("db", db, db_r, 0.9999),
            ):
                cos_g, _ = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_g, tol, f"hif4_fused_gelu_linear {name} {lbl} cos={cos_g:.6f} < {tol}")

            with torch.no_grad():
                d_act_ref = _call_ref_linear(dy, w.detach().t().contiguous()).float()
                dw_qref = _call_ref_linear(dy.t().contiguous(), act_ref.to(x.dtype).t().contiguous()).to(dw.dtype)
            with torch.enable_grad():
                x_tmp = x.detach().float().requires_grad_(True)
                (dx_qref,) = torch.autograd.grad(F.gelu(x_tmp, approximate=approx), (x_tmp,), grad_outputs=d_act_ref)
            for lbl, got, ref in (("dX_qref", dx, dx_qref), ("dW_qref", dw, dw_qref)):
                cos_q, rel_q = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_q, 0.9995, f"hif4_fused_gelu_linear {name} {lbl} cos={cos_q:.6f}")
                self.assertLessEqual(rel_q, 5e-3, f"hif4_fused_gelu_linear {name} {lbl} rel={rel_q:.3e}")

            del x, w, b, dy, y, dx, dw, db, xr, wr, br, yr, dx_r, dw_r, db_r
            _cleanup_cuda()

        if cls is not None:
            mod = cls(80, 100, bias=True).to(device=dev, dtype=torch.bfloat16)
            x3d = torch.randn((37, 1, 80), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y3d = mod(x3d)
            self.assertEqual(y3d.shape, (37, 1, 100))
            y3d.backward(torch.randn_like(y3d) * 0.1)
            self.assertIsNotNone(x3d.grad)

    def test_fused_linear_act_fwd_bwd(self) -> None:
        dev = _require_cuda()
        fn = self._resolve_op("hif4_fused_linear_act")
        self.assertIsNotNone(fn, "hif4_fused_linear_act missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4104)
        sig = inspect.signature(fn)
        act_kw_name = None
        for ak in ("activation", "act", "act_type", "nonlinearity"):
            if ak in sig.parameters:
                act_kw_name = ak
                break

        cases = [
            ("edge_non64_gelu", 37, 80, 100, "gelu"),
            ("edge_non64_silu", 37, 80, 100, "silu"),
            ("vit_fc1_gelu", 2592, 1280, 6912, "gelu"),
            ("lm_qkv_silu", 968, 2048, 2560, "silu"),
        ]
        for name, M, K, N, act_name in cases:
            x = (torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)).requires_grad_(True)
            b = (torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
            dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = b
            if act_kw_name is not None:
                kw[act_kw_name] = act_name
            y = fn(x, w, **kw)
            self.assertEqual(y.shape, (M, N))
            self.assertTrue(torch.isfinite(y).all(), f"{name}: non-finite Y")

            dx, dw, db = torch.autograd.grad(y, (x, w, b), grad_outputs=dy)
            for lbl, ten in (("dX", dx), ("dW", dw), ("db", db)):
                self.assertTrue(torch.isfinite(ten).all(), f"{name}: non-finite {lbl}")

            with torch.no_grad():
                lin_ref = hif4_ref.hif4_gemm_ref(x.detach(), w.detach(), out_dtype=torch.float32) + b.detach().float()
                if act_name == "silu":
                    y_hif4_ref = F.silu(lin_ref).to(y.dtype)
                else:
                    y_hif4_ref = F.gelu(lin_ref, approximate="tanh").to(y.dtype)
            cos_ref, rel_ref = _cos_and_rel_rmse(y, y_hif4_ref)
            self.assertGreaterEqual(cos_ref, 0.9999, f"hif4_fused_linear_act {name} vs CANN ref cos={cos_ref:.6f}")
            self.assertLessEqual(rel_ref, 2e-3, f"hif4_fused_linear_act {name} vs CANN ref rel={rel_ref:.3e}")

            xr = x.detach().float().requires_grad_(True)
            wr = w.detach().float().requires_grad_(True)
            br = b.detach().float().requires_grad_(True)
            z_r = F.linear(xr, wr, br)
            yr = F.silu(z_r) if act_name == "silu" else F.gelu(z_r, approximate="tanh")
            dx_r, dw_r, db_r = torch.autograd.grad(yr, (xr, wr, br), grad_outputs=dy.float())
            for lbl, got, ref, tol in (
                ("dX", dx, dx_r, 0.985),
                ("dW", dw, dw_r, 0.985),
                ("db", db, db_r, 0.990),
            ):
                cos_g, _ = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_g, tol, f"hif4_fused_linear_act {name} {lbl} cos={cos_g:.6f} < {tol}")

            with torch.enable_grad():
                z_tmp = lin_ref.to(x.dtype).float().detach().requires_grad_(True)
                y_tmp = F.silu(z_tmp) if act_name == "silu" else F.gelu(z_tmp, approximate="tanh")
                (dz_qref,) = torch.autograd.grad(y_tmp, (z_tmp,), grad_outputs=dy.float())
            with torch.no_grad():
                dz_bf = dz_qref.to(x.dtype)
                dx_qref = _call_ref_linear(dz_bf, w.detach().t().contiguous()).to(dx.dtype)
                dw_qref = _call_ref_linear(dz_bf.t().contiguous(), x.detach().t().contiguous()).to(dw.dtype)
            for lbl, got, ref in (("dX_qref", dx, dx_qref), ("dW_qref", dw, dw_qref)):
                cos_q, rel_q = _cos_and_rel_rmse(got, ref)
                self.assertGreaterEqual(cos_q, 0.9995, f"hif4_fused_linear_act {name} {lbl} cos={cos_q:.6f}")
                self.assertLessEqual(rel_q, 5e-3, f"hif4_fused_linear_act {name} {lbl} rel={rel_q:.3e}")

            del x, w, b, dy, y, dx, dw, db, xr, wr, br, z_r, yr, dx_r, dw_r, db_r
            _cleanup_cuda()

    def test_fused_gemm_act_quant_and_output_hif4(self) -> None:
        dev = _require_cuda()
        fn_gaq = self._resolve_op("hif4_fused_gemm_act_quant")
        fn_la = self._resolve_op("hif4_fused_linear_act")
        self.assertIsNotNone(fn_gaq, "hif4_fused_gemm_act_quant missing from hif4_ops")
        self.assertIsNotNone(fn_la, "hif4_fused_linear_act missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4105)
        cases = [
            ("edge_non64_gelu", 37, 80, 100, "gelu"),
            ("edge_non64_silu", 37, 80, 100, "silu"),
            ("vit_fc1_gelu", 2592, 1280, 6912, "gelu"),
            ("lm_qkv_silu", 968, 2048, 2560, "silu"),
        ]
        for name, M, K, N, act_name in cases:
            x = torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            w = torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)
            b = torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05

            ap, am, _ = hif4_quantize(x)
            bp, bm, _ = hif4_quantize(w)
            cp, cm, cols_out = fn_gaq(ap, am, bp, bm, bias=b, activation=act_name)
            self.assertEqual(cols_out, N)
            dq_gaq = _call_dequantize(cp, cm, cols=N, dtype=torch.float32)

            cp2, cm2, cols_out2 = fn_la(x, w, bias=b, activation=act_name, output_hif4=True)
            self.assertEqual(cols_out2, N)
            dq_la = _call_dequantize(cp2, cm2, cols=N, dtype=torch.float32)

            z_ref = hif4_ref.hif4_gemm_ref(x, w, out_dtype=torch.float32) + b.float()
            act_ref = F.silu(z_ref) if act_name == "silu" else F.gelu(z_ref, approximate="tanh")
            q_ref = _call_ref_quantize_dequantize(act_ref, round_mode="rtn")

            for tag, got in (("gemm_act_quant", dq_gaq), ("linear_act_out_hif4", dq_la)):
                cos_r, rel_r = _cos_and_rel_rmse(got, q_ref)
                self.assertGreaterEqual(cos_r, 0.9999, f"{tag} {name}: cos={cos_r:.6f} < 0.9999")
                self.assertLessEqual(rel_r, 2e-3, f"{tag} {name}: rel={rel_r:.3e} > 2e-3")

            del x, w, b, ap, am, bp, bm, cp, cm, cp2, cm2, dq_gaq, dq_la, z_ref, act_ref, q_ref
            _cleanup_cuda()

    def test_fused_gemm_swiglu_quant(self) -> None:
        dev = _require_cuda()
        fn_gsq = self._resolve_op("hif4_fused_gemm_swiglu_quant")
        self.assertIsNotNone(fn_gsq, "hif4_fused_gemm_swiglu_quant missing from hif4_ops")

        g = torch.Generator(device=dev).manual_seed(4106)
        cases = [
            ("edge_non64", 37, 80, 100),
            ("lm_fc1_swiglu", 968, 2048, 11008),
        ]
        for name, M, K, H in cases:
            x = torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            w_fc1 = torch.randn((2 * H, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)
            b_fc1 = torch.randn((2 * H,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05

            ap, am, _ = hif4_quantize(x)
            wp, wm, _ = hif4_quantize(w_fc1)
            cp, cm, h_out = fn_gsq(ap, am, wp, wm, bias=b_fc1)
            self.assertEqual(h_out, H)
            dq = _call_dequantize(cp, cm, cols=H, dtype=torch.float32)

            z_ref = hif4_ref.hif4_gemm_ref(x, w_fc1, out_dtype=torch.float32) + b_fc1.float()
            g_ref, u_ref = z_ref.chunk(2, dim=-1)
            sw_ref = F.silu(g_ref) * u_ref
            q_ref = _call_ref_quantize_dequantize(sw_ref, round_mode="rtn")

            cos_r, rel_r = _cos_and_rel_rmse(dq, q_ref)
            self.assertGreaterEqual(cos_r, 0.9999, f"hif4_fused_gemm_swiglu_quant {name}: cos={cos_r:.6f} < 0.9999")
            self.assertLessEqual(rel_r, 2e-3, f"hif4_fused_gemm_swiglu_quant {name}: rel={rel_r:.3e} > 2e-3")

            del x, w_fc1, b_fc1, ap, am, wp, wm, cp, cm, dq, z_ref, g_ref, u_ref, sw_ref, q_ref
            _cleanup_cuda()


class _LedgerResult(unittest.TextTestResult):
    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"[PASS] hif4_ops: {test._testMethodName}: ok", flush=True)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"[SKIP] hif4_ops: {test._testMethodName}: {reason}", flush=True)

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        print(f"[FAIL] hif4_ops: {test._testMethodName}: {err[1]}", flush=True)

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        print(f"[FAIL] hif4_ops: {test._testMethodName}: {err[1]}", flush=True)


if __name__ == "__main__":
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestHiF4FormatAndQuant),
            loader.loadTestsFromTestCase(TestHiF4GemmAndLinear),
            loader.loadTestsFromTestCase(TestHiF4FusedOps),
            loader.loadTestsFromTestCase(TestHiF4CompoundFusion),
        ]
    )
    runner = unittest.TextTestRunner(resultclass=_LedgerResult, verbosity=0)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
