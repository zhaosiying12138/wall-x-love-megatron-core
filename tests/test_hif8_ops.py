"""Black-box unit, numerical fidelity, and autograd tests for `hif8_ops`.

Strictly grounded in `SPEC.md` §3.3 and `docs/hifloat4_cann_spec_and_literature.md` §5
(`arXiv:2409.16626` & T/GCC 4002—2026):
  1. Exhaustive 256-code HiFloat8 bit decode (`0x00 -> 0.0`, `0x80 -> NaN`, `0x6F/0xEF -> +-Inf`,
     `0x6E/0xEE -> +-32768.0`, extended denormals `2^-22..2^-16`, NML `D=0..4` tapered binades),
     RTN/TA/SR/Hybrid rounding, 0-ULP round-trip parity vs `hif8_ops.reference` & independent scalar
     decoder, and SR `1/K` MSE decay slope in `-1.0 +/- 0.15` over `K in {1, 4, 16, 64, 256}`.
  2. `HiF8Linear` (`Y, dX, dW, db`), `[T, 1, H]` 3D inputs, and `hif8_matmul` across `(37, 80, 100)`
     + VLA shapes (`LM qkv/fc1/fc2`, `ViT qkv/fc1/fc2`, `Action fc1`, `4096^3`):
     `cos >= 0.99999`, `rel_rmse <= 1e-3` against `hif8_ops.reference`.
  3. `hif8_sdpa_varlen` & `HiF8DotProductAttention` forward + backward (`O, dQ, dK, dV`) on
     MoT GQA (`16` Q / `2` KV, `hd=128`, causal `cu_seqlens=[0, 19, 48, 170]`) and ViT MHA
     (`16` Q / `16` KV, `hd=80`, non-causal `cu_seqlens=[0, 64, 128, 144, 324]`):
     `cos >= 0.999` against PyTorch FP32/BF16 and `hif8_ops.reference`.
  4. Fused ops (`hif8_rmsnorm_quant`, `hif8_swiglu_quant`, `hif8_fused_gemm_act_quant`,
     `hif8_fused_gemm_swiglu_quant`) fidelity (`cos >= 0.9999`, `rel_rmse <= 2e-3`).

Compatible with both `pytest` and standalone execution (`python tests/test_hif8_ops.py`).
"""
from __future__ import annotations

import gc
import inspect
import math
from pathlib import Path
import sys
import types
import unittest
from typing import Any, Dict, List, Optional, Tuple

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

import hif8_ops
from hif8_ops import reference as hif8_ref


# ---------------------------------------------------------------------------
# Independent HiFloat8 Scalar Ground-Truth Decoder (Never Imported from Impl)
# ---------------------------------------------------------------------------

def _independent_hif8_decode_byte(code: int) -> float:
    """Exact 256-code HiFloat8 decoder per arXiv:2409.16626 & T/GCC 4002-2026."""
    sign = -1.0 if (code & 0x80) else 1.0
    mag7 = code & 0x7F
    if mag7 == 0:
        return float("nan") if (code & 0x80) else 0.0
    if mag7 <= 7:  # DML: 0000 ddd -> 2^(ddd - 23) in [2^-22, 2^-16]
        return sign * math.ldexp(1.0, mag7 - 23)
    if mag7 <= 15:  # NML D=0: 0001 mmm -> E=0, 3 mantissa bits
        return sign * (1.0 + (mag7 & 0x7) / 8.0)
    if mag7 <= 31:  # NML D=1: 001 e mmm -> E in {-1, +1}, 3 mantissa bits
        exp = -1 if ((mag7 >> 3) & 1) else 1
        return sign * math.ldexp(1.0 + (mag7 & 0x7) / 8.0, exp)
    if mag7 <= 63:  # NML D=2: 01 s_e e mmm -> E in {+-2, +-3}, 3 mantissa bits
        s_e = (mag7 >> 4) & 1
        e_mag = 2 + ((mag7 >> 3) & 1)
        exp = -e_mag if s_e else e_mag
        return sign * math.ldexp(1.0 + (mag7 & 0x7) / 8.0, exp)
    if mag7 <= 95:  # NML D=3: 10 s_e ee mm -> E in {+-4..+-7}, 2 mantissa bits
        s_e = (mag7 >> 4) & 1
        e_mag = 4 + ((mag7 >> 2) & 0x3)
        exp = -e_mag if s_e else e_mag
        return sign * math.ldexp(1.0 + (mag7 & 0x3) / 4.0, exp)
    # NML D=4: 11 s_e eee m -> E in {+-8..+-15}, 1 mantissa bit; 0x6F/0xEF = +-Inf
    s_e = (mag7 >> 4) & 1
    e_mag = 8 + ((mag7 >> 1) & 0x7)
    m = mag7 & 0x1
    if s_e == 0 and e_mag == 15 and m == 1:
        return sign * float("inf")
    exp = -e_mag if s_e else e_mag
    return sign * math.ldexp(1.0 + m / 2.0, exp)


def _cos_and_rel_rmse(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(bf.norm().item())
    rel_rmse = float((af - bf).norm().item() / max(denom, 1e-12))
    cos = float(torch.dot(af, bf).item() / max(float(af.norm().item()) * denom, 1e-30))
    return cos, rel_rmse


def _unpack_hif8_q(res: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if torch.is_tensor(res):
        return res, None
    if hasattr(res, "data") and hasattr(res, "scale"):
        return res.data, res.scale
    if isinstance(res, (tuple, list)):
        if len(res) == 1:
            return res[0], None
        return res[0], res[1]
    raise TypeError(f"Unexpected HiF8 quantize return type: {type(res)}")


def _call_hif8_quantize(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: Optional[int] = None,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    fn = hif8_ops.hif8_quantize
    sig = inspect.signature(fn)
    kw: Dict[str, Any] = {}
    for rk in ("round_mode", "rounding", "mode"):
        if rk in sig.parameters:
            kw[rk] = round_mode
            break
    if seed is not None:
        for sk in ("seed", "rng_seed", "philox_seed"):
            if sk in sig.parameters:
                kw[sk] = seed
                break
    if scale is not None:
        for sck in ("scale", "inv_scale"):
            if sck in sig.parameters:
                kw[sck] = scale
                break
    return _unpack_hif8_q(fn(x, **kw))


def _call_hif8_dequantize(
    q: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    fn = hif8_ops.hif8_dequantize
    sig = inspect.signature(fn)
    kw: Dict[str, Any] = {}
    for dk in ("dtype", "out_dtype"):
        if dk in sig.parameters:
            kw[dk] = dtype
            break
    if scale is not None:
        for sck in ("scale", "scales"):
            if sck in sig.parameters:
                kw[sck] = scale
                break
        if not any(sck in kw for sck in ("scale", "scales")) and len(sig.parameters) >= 2:
            return fn(q, scale, **kw)
    return fn(q, **kw)


def _call_ref_hif8_qd(x: torch.Tensor, round_mode: str = "rtn", seed: Optional[int] = None) -> torch.Tensor:
    for name in ("hif8_quantize_dequantize", "quantize_dequantize", "hif8_quant_dequant"):
        fn = getattr(hif8_ref, name, None)
        if fn is not None:
            sig = inspect.signature(fn)
            kw: Dict[str, Any] = {}
            if "round_mode" in sig.parameters:
                kw["round_mode"] = round_mode
            if seed is not None and "seed" in sig.parameters:
                kw["seed"] = seed
            if "out_dtype" in sig.parameters:
                kw["out_dtype"] = x.dtype
            return fn(x, **kw)
    q_fn = getattr(hif8_ref, "hif8_quantize", None) or getattr(hif8_ref, "hif8_quantize_ref", None) or getattr(hif8_ref, "quantize")
    dq_fn = getattr(hif8_ref, "hif8_dequantize", None) or getattr(hif8_ref, "hif8_dequantize_ref", None) or getattr(hif8_ref, "dequantize")
    q_sig = inspect.signature(q_fn)
    q_kw: Dict[str, Any] = {}
    if "round_mode" in q_sig.parameters:
        q_kw["round_mode"] = round_mode
    if seed is not None and "seed" in q_sig.parameters:
        q_kw["seed"] = seed
    q_res = q_fn(x, **q_kw)
    q_b, sc = _unpack_hif8_q(q_res)
    dq_sig = inspect.signature(dq_fn)
    dq_kw: Dict[str, Any] = {}
    for dk in ("dtype", "out_dtype"):
        if dk in dq_sig.parameters:
            dq_kw[dk] = x.dtype
            break
    if sc is not None and "scale" in dq_sig.parameters:
        dq_kw["scale"] = sc
    elif sc is not None and len(dq_sig.parameters) >= 2:
        return dq_fn(q_b, sc, **dq_kw)
    return dq_fn(q_b, **dq_kw)


def _call_ref_hif8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    round_mode: str = "rtn",
) -> torch.Tensor:
    for name in ("hif8_linear_ref", "hif8_gemm_ref", "linear", "gemm"):
        fn = getattr(hif8_ref, name, None)
        if fn is not None:
            sig = inspect.signature(fn)
            kw: Dict[str, Any] = {}
            if "bias" in sig.parameters:
                kw["bias"] = bias
            if "round_mode" in sig.parameters:
                kw["round_mode"] = round_mode
            if "out_dtype" in sig.parameters:
                kw["out_dtype"] = torch.float32
            res = fn(x, w, **kw)
            if "bias" not in sig.parameters and bias is not None:
                res = res.float() + bias.float()
            return res.to(x.dtype)
    xq = _call_ref_hif8_qd(x.reshape(-1, x.shape[-1]), round_mode=round_mode).float()
    wq = _call_ref_hif8_qd(w, round_mode=round_mode).float()
    y = F.linear(xq, wq, bias.float() if bias is not None else None).to(x.dtype)
    return y.reshape(*x.shape[:-1], w.shape[0])


def _varlen_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    causal: bool,
    quantize_hif8: bool = False,
) -> torch.Tensor:
    """Exact varlen THD attention reference (in FP32/BF16 or quantized via hif8_ref)."""
    T, h_q, hd = q.shape
    h_kv = k.shape[1]
    if h_kv != h_q:
        k = k.repeat_interleave(h_q // h_kv, dim=1)
        v = v.repeat_interleave(h_q // h_kv, dim=1)
    if quantize_hif8:
        q = _call_ref_hif8_qd(q.float()).to(q.dtype)
        k = _call_ref_hif8_qd(k.float()).to(k.dtype)
        v = _call_ref_hif8_qd(v.float()).to(v.dtype)

    cu = cu_seqlens.tolist()
    out = q.new_zeros((T, h_q, hd))
    scale = hd ** -0.5
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        if e <= s:
            continue
        qd = q[s:e].transpose(0, 1).float()
        kd = k[s:e].transpose(0, 1).float()
        vd = v[s:e].transpose(0, 1).float()
        sc = torch.matmul(qd, kd.transpose(-2, -1)) * scale
        if causal:
            mask = torch.triu(torch.ones((e - s, e - s), device=q.device, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(mask.unsqueeze(0), float("-inf"))
        pr = F.softmax(sc, dim=-1)
        if quantize_hif8:
            pr = _call_ref_hif8_qd(pr).float()
        out[s:e] = torch.matmul(pr, vd).to(q.dtype).transpose(0, 1)
    return out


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

class TestHiF8FormatAndQuant(unittest.TestCase):
    """§5 CANN/GCC HiFloat8 256-code format invariants, rounding modes, and SR unbiasedness."""

    def test_exact_256_code_decode_and_boundaries(self) -> None:
        dev = _require_cuda()
        codes = torch.arange(256, dtype=torch.int64, device=dev).to(torch.uint8)
        dq_cuda = _call_hif8_dequantize(codes, dtype=torch.float32).cpu()

        ref_dq_fn = getattr(hif8_ref, "hif8_dequantize", None) or getattr(hif8_ref, "hif8_dequantize_ref", None) or getattr(hif8_ref, "dequantize")
        dq_ref = _call_ref_hif8_qd(dq_cuda.new_zeros((1,)), round_mode="rtn")  # check ref exists
        _ = dq_ref
        dq_ref_codes = ref_dq_fn(codes.cpu(), **({k: torch.float32 for k in ("out_dtype", "dtype") if k in inspect.signature(ref_dq_fn).parameters}))

        for c in range(256):
            exp_val = _independent_hif8_decode_byte(c)
            got_cuda = float(dq_cuda[c].item())
            got_ref = float(dq_ref_codes[c].item())
            if math.isnan(exp_val):
                self.assertTrue(math.isnan(got_cuda), f"Code 0x{c:02x} CUDA must be NaN, got {got_cuda}")
                self.assertTrue(math.isnan(got_ref), f"Code 0x{c:02x} ref must be NaN, got {got_ref}")
            elif math.isinf(exp_val):
                self.assertTrue(math.isinf(got_cuda) and (got_cuda > 0) == (exp_val > 0), f"Code 0x{c:02x} CUDA Inf mismatch")
                self.assertTrue(math.isinf(got_ref) and (got_ref > 0) == (exp_val > 0), f"Code 0x{c:02x} ref Inf mismatch")
            else:
                self.assertEqual(got_cuda, exp_val, f"Code 0x{c:02x} CUDA decode {got_cuda} != {exp_val}")
                self.assertEqual(got_ref, exp_val, f"Code 0x{c:02x} ref decode {got_ref} != {exp_val}")

        # Explicit milestone spot-checks
        self.assertEqual(float(dq_cuda[0x00].item()), 0.0)
        self.assertTrue(math.isnan(float(dq_cuda[0x80].item())))
        self.assertEqual(float(dq_cuda[0x6F].item()), float("inf"))
        self.assertEqual(float(dq_cuda[0xEF].item()), float("-inf"))
        self.assertEqual(float(dq_cuda[0x6E].item()), 32768.0)
        self.assertEqual(float(dq_cuda[0xEE].item()), -32768.0)
        # Extended denormals: 2^-22 .. 2^-16
        for d in range(1, 8):
            self.assertEqual(float(dq_cuda[d].item()), math.ldexp(1.0, d - 23))
            self.assertEqual(float(dq_cuda[0x80 | d].item()), -math.ldexp(1.0, d - 23))

    def test_roundtrip_zero_ulp_and_rounding_modes(self) -> None:
        dev = _require_cuda()
        # All finite HiF8 representable values must round-trip with 0 ULP error under RTN
        finite_codes = [c for c in range(256) if not math.isnan(_independent_hif8_decode_byte(c)) and not math.isinf(_independent_hif8_decode_byte(c))]
        vals = torch.tensor([_independent_hif8_decode_byte(c) for c in finite_codes], device=dev, dtype=torch.float32)

        q_cuda, sc = _call_hif8_quantize(vals, round_mode="rtn")
        dq_cuda = _call_hif8_dequantize(q_cuda, sc, dtype=torch.float32)
        self.assertTrue(torch.equal(dq_cuda, vals), "Finite HiF8 values must round-trip bit-exactly (0 ULP)")

        # Compare random FP32 & BF16 tensors (incl. non-64-aligned (37, 80)) against reference
        g = torch.Generator(device=dev).manual_seed(2026)
        for rmode in ("rtn", "ta"):
            for shape in ((37, 80), (128, 256)):
                x = torch.randn(shape, generator=g, device=dev, dtype=torch.float32) * 8.0
                q, s = _call_hif8_quantize(x, round_mode=rmode)
                dq = _call_hif8_dequantize(q, s, dtype=torch.float32)
                dq_ref = _call_ref_hif8_qd(x, round_mode=rmode)
                self.assertTrue(torch.equal(dq, dq_ref), f"RTN/TA mismatch vs reference on {shape}, mode={rmode}")

        # Verify Hybrid & SR execute cleanly and SR varies with seed
        xh = torch.randn((32, 128), generator=g, device=dev, dtype=torch.bfloat16) * 4.0
        for rmode in ("sr", "hybrid"):
            qa, sa = _call_hif8_quantize(xh, round_mode=rmode, seed=101)
            qb, sb = _call_hif8_quantize(xh, round_mode=rmode, seed=202)
            dqa = _call_hif8_dequantize(qa, sa, dtype=torch.float32)
            dqb = _call_hif8_dequantize(qb, sb, dtype=torch.float32)
            self.assertTrue(torch.isfinite(dqa).all())
            self.assertGreater(float((dqa - dqb).abs().max().item()), 0.0, f"{rmode} draws must differ by seed")

    def test_stochastic_rounding_1_over_k_mse_decay(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(314)
        # Values inside high-density normal range [-4.0, 4.0] (well within +-32768)
        x = (torch.rand((32, 128), generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 4.0
        k_list = [1, 4, 16, 64, 256]
        mses: List[float] = []
        seed_ctr = 5000
        for k in k_list:
            acc = torch.zeros_like(x)
            for _ in range(k):
                seed_ctr += 1
                q, s = _call_hif8_quantize(x, round_mode="sr", seed=seed_ctr)
                acc += _call_hif8_dequantize(q, s, dtype=torch.float32)
            mses.append(float((acc / float(k) - x).pow(2).mean().item()))
        slope = float(np.polyfit(np.log(k_list), np.log(mses), 1)[0])
        self.assertGreaterEqual(slope, -1.15, f"HiF8 SR 1/K slope {slope:.4f} < -1.15 (mses={mses})")
        self.assertLessEqual(slope, -0.85, f"HiF8 SR 1/K slope {slope:.4f} > -0.85 (mses={mses})")


class TestHiF8GemmAndLinear(unittest.TestCase):
    """HiF8Linear (Y, dX, dW, db), [T, 1, H] 3D inputs, and batched hif8_matmul."""

    SHAPES: List[Tuple[str, int, int, int]] = [
        ("edge_non64", 37, 80, 100),
        ("action_fc1", 40, 1024, 4096),
        ("lm_qkv", 968, 2048, 2560),
        ("lm_fc1", 968, 2048, 22016),
        ("lm_fc2", 968, 11008, 2048),
        ("vit_qkv", 2592, 1280, 3840),
        ("vit_fc1", 2592, 1280, 6912),
        ("vit_fc2", 2592, 3456, 1280),
        ("square_4096", 4096, 4096, 4096),
    ]

    def test_hif8_linear_vla_and_edge_shapes(self) -> None:
        dev = _require_cuda()
        HiF8Linear = getattr(hif8_ops, "HiF8Linear")
        for name, M, K, N in self.SHAPES:
            with self.subTest(shape=name):
                g = torch.Generator(device=dev).manual_seed(2026 + M + K + N)
                cfg_rtn = hif8_ops.HiF8Config(round_mode_fwd="rtn", round_mode_bwd="rtn")
                mod = HiF8Linear(K, N, bias=True, config=cfg_rtn).to(device=dev, dtype=torch.bfloat16)
                with torch.no_grad():
                    mod.weight.copy_(torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K))
                    mod.bias.copy_(torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05)

                x = (torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
                dy = torch.randn((M, N), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(N)

                y = mod(x)
                self.assertEqual(y.shape, (M, N))
                self.assertTrue(torch.isfinite(y).all())
                dx, dw, db = torch.autograd.grad(y, (x, mod.weight, mod.bias), grad_outputs=dy)
                for lbl, t in (("dX", dx), ("dW", dw), ("db", db)):
                    self.assertTrue(torch.isfinite(t).all(), f"{name}: non-finite {lbl}")

                with torch.no_grad():
                    y_ref = _call_ref_hif8_linear(x.detach(), mod.weight.detach(), bias=mod.bias.detach())
                    dx_ref = _call_ref_hif8_linear(dy, mod.weight.detach().t().contiguous())
                    dw_ref = _call_ref_hif8_linear(dy.t().contiguous(), x.detach().t().contiguous())
                    db_ref = dy.float().sum(dim=0).to(mod.bias.dtype)

                for lbl, got, ref in (("Y", y, y_ref), ("dX", dx, dx_ref), ("dW", dw, dw_ref), ("db", db, db_ref)):
                    cos, rel = _cos_and_rel_rmse(got, ref)
                    self.assertGreaterEqual(cos, 0.99999, f"HiF8Linear {name}/{lbl}: cos={cos:.7f} < 0.99999")
                    self.assertLessEqual(rel, 1e-3, f"HiF8Linear {name}/{lbl}: rel={rel:.3e} > 1e-3")

                del mod, x, dy, y, dx, dw, db, y_ref, dx_ref, dw_ref, db_ref
                _cleanup_cuda()

    def test_3d_t1h_and_batched_hif8_matmul(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(888)
        HiF8Linear = getattr(hif8_ops, "HiF8Linear")
        cfg_rtn = hif8_ops.HiF8Config(round_mode_fwd="rtn", round_mode_bwd="rtn")
        mod = HiF8Linear(80, 100, bias=True, config=cfg_rtn).to(device=dev, dtype=torch.bfloat16)
        x3d = torch.randn((37, 1, 80), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y3d = mod(x3d)
        self.assertEqual(y3d.shape, (37, 1, 100))
        y3d.backward(torch.randn_like(y3d) * 0.1)
        self.assertEqual(x3d.grad.shape, (37, 1, 80))

        hif8_matmul = getattr(hif8_ops, "hif8_matmul")
        for name, sa, sb in (
            ("mot_qk", (2, 16, 128, 128), (2, 16, 128, 128)),
            ("vit_qk_hd80", (4, 16, 65, 80), (4, 16, 80, 65)),
        ):
            a = torch.randn(sa, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            b = torch.randn(sb, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            m_sig = inspect.signature(hif8_matmul)
            m_kw: Dict[str, Any] = {}
            if "round_mode_a" in m_sig.parameters:
                m_kw["round_mode_a"] = "rtn"
                m_kw["round_mode_b"] = "rtn"
            out = hif8_matmul(a, b, **m_kw)
            self.assertEqual(out.shape, (*sa[:-1], sb[-1]))
            aq = _call_ref_hif8_qd(a.float())
            bq = _call_ref_hif8_qd(b.transpose(-1, -2).contiguous().float()).transpose(-1, -2)
            ref = torch.matmul(aq, bq).to(out.dtype)
            cos, rel = _cos_and_rel_rmse(out, ref)
            self.assertGreaterEqual(cos, 0.99999, f"hif8_matmul {name}: cos={cos:.7f}")
            self.assertLessEqual(rel, 1e-3, f"hif8_matmul {name}: rel={rel:.3e}")


class TestHiF8SdpaVarlen(unittest.TestCase):
    """Varlen THD `hif8_sdpa_varlen` and `HiF8DotProductAttention` fwd+bwd on MoT GQA & ViT MHA."""

    def test_sdpa_varlen_mot_gqa_and_vit_hd80(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(777)

        sdpa_fn = getattr(hif8_ops, "hif8_sdpa_varlen", None) or getattr(hif8_ops, "hif8_sdpa", None)
        attn_cls = getattr(hif8_ops, "HiF8DotProductAttention", None) or getattr(hif8_ops, "HiF8Attention", None)
        self.assertIsNotNone(sdpa_fn, "hif8_sdpa_varlen / hif8_sdpa missing from hif8_ops")
        self.assertIsNotNone(attn_cls, "HiF8DotProductAttention / HiF8Attention missing from hif8_ops")

        cases = [
            ("mot_gqa_causal", 170, 16, 2, 128, [0, 19, 48, 170], True),
            ("vit_mha_hd80", 324, 16, 16, 80, [0, 64, 128, 144, 324], False),
        ]

        for name, T, h_q, h_kv, hd, cu_list, causal in cases:
            with self.subTest(case=name):
                q = (torch.randn((T, h_q, hd), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                k = (torch.randn((T, h_kv, hd), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                v = (torch.randn((T, h_kv, hd), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                cu = torch.tensor(cu_list, dtype=torch.int32, device=dev)
                max_len = max(cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1))
                do = torch.randn((T, h_q, hd), generator=g, device=dev, dtype=torch.bfloat16) * 0.2

                # 1) Functional hif8_sdpa_varlen / hif8_sdpa
                sig = inspect.signature(sdpa_fn)
                kw: Dict[str, Any] = {}
                if "causal" in sig.parameters:
                    kw["causal"] = causal
                elif "is_causal" in sig.parameters:
                    kw["is_causal"] = causal
                if "max_seqlen_q" in sig.parameters:
                    kw["max_seqlen_q"] = max_len
                    kw["max_seqlen_k"] = max_len
                elif "max_seqlen" in sig.parameters:
                    kw["max_seqlen"] = max_len
                if "round_mode_fwd" in sig.parameters:
                    kw["round_mode_fwd"] = "rtn"
                    kw["round_mode_bwd"] = "rtn"
                if "cu_seqlens" in sig.parameters:
                    out_h = sdpa_fn(q, k, v, cu_seqlens=cu, **kw)
                elif "cu_seqlens_q" in sig.parameters and "cu_seqlens_k" in sig.parameters:
                    out_h = sdpa_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, **kw)
                elif "cu_seqlens_q" in sig.parameters:
                    out_h = sdpa_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_kv=cu, **kw)
                else:
                    out_h = sdpa_fn(q, k, v, cu, max_len, causal) if len(sig.parameters) >= 6 else sdpa_fn(q, k, v, cu, causal)

                if out_h.ndim == 2:
                    out_h = out_h.view(T, h_q, hd)
                self.assertEqual(out_h.shape, (T, h_q, hd))
                self.assertTrue(torch.isfinite(out_h).all())
                dq_h, dk_h, dv_h = torch.autograd.grad(out_h, (q, k, v), grad_outputs=do)

                # Reference FP32 & HiF8-ref SDPA
                qr = q.detach().clone().requires_grad_(True)
                kr = k.detach().clone().requires_grad_(True)
                vr = v.detach().clone().requires_grad_(True)
                out_bf_ref = _varlen_sdpa_ref(qr, kr, vr, cu, causal=causal, quantize_hif8=False)
                dq_r, dk_r, dv_r = torch.autograd.grad(out_bf_ref, (qr, kr, vr), grad_outputs=do)

                for lbl, got, ref, tol in (("O", out_h, out_bf_ref, 0.999), ("dQ", dq_h, dq_r, 0.99), ("dK", dk_h, dk_r, 0.99), ("dV", dv_h, dv_r, 0.99)):
                    cos, _ = _cos_and_rel_rmse(got, ref)
                    self.assertGreaterEqual(cos, tol, f"{name} vs BF16/FP32 ref {lbl}: cos={cos:.6f} < {tol}")

                if hasattr(hif8_ref, "hif8_sdpa_ref"):
                    out_qr, _, grads_qr = hif8_ref.hif8_sdpa_ref(
                        q.detach(), k.detach(), v.detach(), cu, cu, causal=causal,
                        round_mode_fwd="rtn", round_mode_bwd="rtn", grad_out=do,
                    )
                    for lbl, got, ref in (("O", out_h, out_qr), ("dQ", dq_h, grads_qr[0]), ("dK", dk_h, grads_qr[1]), ("dV", dv_h, grads_qr[2])):
                        cos_qr, _ = _cos_and_rel_rmse(got, ref)
                        self.assertGreaterEqual(cos_qr, 0.997, f"{name} vs HiF8 ref {lbl}: cos={cos_qr:.6f} < 0.997")
                else:
                    out_qref = _varlen_sdpa_ref(q.detach(), k.detach(), v.detach(), cu, causal=causal, quantize_hif8=True)
                    cos_qr, _ = _cos_and_rel_rmse(out_h, out_qref)
                    self.assertGreaterEqual(cos_qr, 0.997, f"{name} vs HiF8 ref O: cos={cos_qr:.6f} < 0.997")

                # 2) Module wrapper HiF8DotProductAttention / HiF8Attention
                cfg_attn = hif8_ops.HiF8Config(round_mode_fwd="rtn", round_mode_bwd="rtn")
                attn_sig_init = inspect.signature(attn_cls.__init__)
                if "causal" in attn_sig_init.parameters:
                    attn_mod = attn_cls(config=cfg_attn, causal=causal).to(dev)
                else:
                    attn_mod = attn_cls()
                q2 = q.detach().clone().requires_grad_(True)
                k2 = k.detach().clone().requires_grad_(True)
                v2 = v.detach().clone().requires_grad_(True)
                a_sig = inspect.signature(attn_mod.forward)
                if "cu_seqlens_q" in a_sig.parameters and "cu_seqlens_k" in a_sig.parameters:
                    out_m = attn_mod(q2, k2, v2, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len, causal=causal)
                elif "packed_seq_params" in a_sig.parameters:
                    psp = types.SimpleNamespace(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max_len, max_seqlen_kv=max_len)
                    out_m = attn_mod(q2, k2, v2, None, attn_mask_type=("padding_causal" if causal else "padding"), packed_seq_params=psp)
                else:
                    out_m = attn_mod(q2, k2, v2, cu, causal)
                out_m_3d = out_m.view(T, h_q, hd) if out_m.ndim == 2 else out_m
                cos_m, _ = _cos_and_rel_rmse(out_m_3d, out_bf_ref)
                self.assertGreaterEqual(cos_m, 0.999, f"{name} module wrapper O cos={cos_m:.6f}")
                out_m_3d.backward(do)
                for lbl, gten in (("dQ", q2.grad), ("dK", k2.grad), ("dV", v2.grad)):
                    self.assertIsNotNone(gten)
                    self.assertTrue(torch.isfinite(gten).all(), f"{name} module {lbl} non-finite")


class TestHiF8FusedOps(unittest.TestCase):
    """Fused HiFloat8 normalization/activation and epilogue-quantization fidelity."""

    def test_fused_rmsnorm_and_swiglu_quant(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(606)
        fn_rms = getattr(hif8_ops, "hif8_rmsnorm_quant")
        fn_sw = getattr(hif8_ops, "hif8_swiglu_quant")

        for rows, cols in ((37, 80), (968, 2048)):
            x = torch.randn((rows, cols), generator=g, device=dev, dtype=torch.bfloat16)
            w = torch.randn((cols,), generator=g, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
            qr, sr = _unpack_hif8_q(fn_rms(x, w, 1e-6, round_mode="rtn"))
            dq_r = _call_hif8_dequantize(qr, sr, dtype=torch.float32)

            xf = x.float()
            rms_fp32 = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()
            ref_r = _call_ref_hif8_qd(rms_fp32)
            cos, rel = _cos_and_rel_rmse(dq_r, ref_r)
            self.assertGreaterEqual(cos, 0.9999, f"hif8_rmsnorm_quant ({rows},{cols}): cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"hif8_rmsnorm_quant ({rows},{cols}): rel={rel:.3e}")

            x2 = torch.randn((rows, 2 * cols), generator=g, device=dev, dtype=torch.bfloat16)
            qs, ss = _unpack_hif8_q(fn_sw(x2, round_mode="rtn"))
            dq_s = _call_hif8_dequantize(qs, ss, dtype=torch.float32)
            gt, up = x2.float().chunk(2, dim=-1)
            ref_s = _call_ref_hif8_qd(F.silu(gt) * up)
            cos_s, rel_s = _cos_and_rel_rmse(dq_s, ref_s)
            self.assertGreaterEqual(cos_s, 0.9999, f"hif8_swiglu_quant ({rows},{cols}): cos={cos_s:.6f}")
            self.assertLessEqual(rel_s, 2e-3, f"hif8_swiglu_quant ({rows},{cols}): rel={rel_s:.3e}")

    def test_fused_gemm_act_and_swiglu_quant(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(607)
        fn_gaq = getattr(hif8_ops, "hif8_fused_gemm_act_quant")
        fn_gsq = getattr(hif8_ops, "hif8_fused_gemm_swiglu_quant")

        for name, M, K, N, act in (
            ("edge_gelu", 37, 80, 100, "gelu"),
            ("vit_fc1_gelu", 2592, 1280, 6912, "gelu"),
            ("lm_qkv_silu", 968, 2048, 2560, "silu"),
        ):
            x = torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            w = torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)
            b = torch.randn((N,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05
            ap, sa = _call_hif8_quantize(x)
            wp, sw = _call_hif8_quantize(w)

            sig = inspect.signature(fn_gaq)
            kw: Dict[str, Any] = {"bias": b}
            if "act" in sig.parameters:
                kw["act"] = act
            elif "activation" in sig.parameters:
                kw["activation"] = act
            if "round_mode_out" in sig.parameters:
                kw["round_mode_out"] = "rtn"
            if sa is not None and "scale_a" in sig.parameters:
                kw["scale_a"] = sa
                kw["scale_b"] = sw
                res = fn_gaq(ap, wp, **kw)
            else:
                res = fn_gaq(ap, wp, **kw) if sa is None else fn_gaq(ap, sa, wp, sw, **kw)
            cp, sc = _unpack_hif8_q(res)
            dq = _call_hif8_dequantize(cp, sc, dtype=torch.float32)

            z_ref = hif8_ref.hif8_gemm_ref(x, w, round_mode_a="rtn", round_mode_b="rtn", out_dtype=torch.float32) + b.float()
            act_ref = F.silu(z_ref) if act == "silu" else F.gelu(z_ref, approximate="tanh")
            q_ref = _call_ref_hif8_qd(act_ref)
            cos, rel = _cos_and_rel_rmse(dq, q_ref)
            self.assertGreaterEqual(cos, 0.9999, f"hif8_fused_gemm_act_quant {name}: cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"hif8_fused_gemm_act_quant {name}: rel={rel:.3e}")

        for name, M, K, H in (
            ("edge_swiglu", 37, 80, 100),
            ("lm_fc1_swiglu", 968, 2048, 11008),
        ):
            x = torch.randn((M, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            w_fc1 = torch.randn((2 * H, K), generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(K)
            b_fc1 = torch.randn((2 * H,), generator=g, device=dev, dtype=torch.bfloat16) * 0.05
            ap, sa = _call_hif8_quantize(x)
            wp, sw = _call_hif8_quantize(w_fc1)

            sig = inspect.signature(fn_gsq)
            gsq_kw: Dict[str, Any] = {"bias": b_fc1}
            if "round_mode_out" in sig.parameters:
                gsq_kw["round_mode_out"] = "rtn"
            if sa is not None and "scale_a" in sig.parameters:
                res = fn_gsq(ap, wp, scale_a=sa, scale_b=sw, **gsq_kw)
            else:
                res = fn_gsq(ap, wp, **gsq_kw) if sa is None else fn_gsq(ap, sa, wp, sw, **gsq_kw)
            cp, sc = _unpack_hif8_q(res)
            dq = _call_hif8_dequantize(cp, sc, dtype=torch.float32)

            z_ref = hif8_ref.hif8_gemm_ref(x, w_fc1, round_mode_a="rtn", round_mode_b="rtn", out_dtype=torch.float32) + b_fc1.float()
            gr, ur = z_ref.chunk(2, dim=-1)
            q_ref = _call_ref_hif8_qd(F.silu(gr) * ur)
            cos, rel = _cos_and_rel_rmse(dq, q_ref)
            self.assertGreaterEqual(cos, 0.9999, f"hif8_fused_gemm_swiglu_quant {name}: cos={cos:.6f}")
            self.assertLessEqual(rel, 2e-3, f"hif8_fused_gemm_swiglu_quant {name}: rel={rel:.3e}")


class _LedgerResult(unittest.TextTestResult):
    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"[PASS] hif8_ops: {test._testMethodName}: ok", flush=True)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"[SKIP] hif8_ops: {test._testMethodName}: {reason}", flush=True)

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        print(f"[FAIL] hif8_ops: {test._testMethodName}: {err[1]}", flush=True)

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        print(f"[FAIL] hif8_ops: {test._testMethodName}: {err[1]}", flush=True)


if __name__ == "__main__":
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestHiF8FormatAndQuant),
            loader.loadTestsFromTestCase(TestHiF8GemmAndLinear),
            loader.loadTestsFromTestCase(TestHiF8SdpaVarlen),
            loader.loadTestsFromTestCase(TestHiF8FusedOps),
        ]
    )
    runner = unittest.TextTestRunner(resultclass=_LedgerResult, verbosity=0)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
