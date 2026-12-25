"""Strict CANN / T/GCC 4002-2026 pure-PyTorch reference for HiFloat8 (HiF8).

Exact 8-bit tapered-precision layout (arXiv:2409.16626):
- [7]: Sign S (0=pos, 1=neg)
- [6:0] Dot-prefix encoded magnitude/exponent/mantissa (128 codes, 38 binades 2^-22..2^+15):
  - 0x00: +0.0 (unique zero)
  - 0x80: NaN
  - 0000_ddd (ddd=1..7): Extended denormals E = ddd - 23 in [-22, -16], 0 mantissa bits
  - 0001_mmm (D=0): E = 0, 3 mantissa bits
  - 001_e_mmm (D=1): E = (-1)^e * 1, 3 mantissa bits
  - 01_se_e_mmm (D=2): E = (-1)^se * (2 + e), 3 mantissa bits
  - 10_se_ee_mm (D=3): E = (-1)^se * (4 + ee), 2 mantissa bits
  - 11_se_eee_m (D=4): E = (-1)^se * (8 + eee), 1 mantissa bit
    - 0x6E / 0xEE: +-32768.0 (max finite)
    - 0x6F / 0xEF: +Inf / -Inf
- Every finite HiF8 value injects bit-exactly (0 ULP) into BF16.
- Rounding modes: "rtn", "ta" (ties away from zero), "sr" (Philox-4x32-10), "hybrid".
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _build_hif8_tables() -> Tuple[torch.Tensor, torch.Tensor]:
    vals_f32 = torch.zeros(256, dtype=torch.float32)
    bf16_u16 = torch.zeros(256, dtype=torch.int32)

    for code in range(256):
        sign = (code >> 7) & 1
        mag_code = code & 0x7F
        sgn = -1.0 if sign else 1.0

        if mag_code == 0:
            if sign == 0:
                v = 0.0
                bf = 0x0000
            else:
                v = float("nan")
                bf = 0x7FC0
        elif mag_code < 8:
            # Extended denormals: E in [-22, -16], 0 mantissa bits
            e = mag_code - 23
            v = sgn * math.ldexp(1.0, e)
            bf = (sign << 15) | ((e + 127) << 7)
        elif mag_code < 16:
            # D=0: E = 0, 3 mantissa bits
            m = mag_code & 7
            v = sgn * (1.0 + m / 8.0)
            bf = (sign << 15) | (127 << 7) | (m << 4)
        elif mag_code < 32:
            # D=1: 001_e_mmm, E = +1 (e=0) or -1 (e=1), 3 mantissa bits
            e_bit = (mag_code >> 3) & 1
            m = mag_code & 7
            e = -1 if e_bit else 1
            v = sgn * math.ldexp(1.0 + m / 8.0, e)
            bf = (sign << 15) | ((e + 127) << 7) | (m << 4)
        elif mag_code < 64:
            # D=2: 01_se_e_mmm, E = (-1)^se * (2 + e), 3 mantissa bits
            se = (mag_code >> 4) & 1
            e_val = 2 + ((mag_code >> 3) & 1)
            e = -e_val if se else e_val
            m = mag_code & 7
            v = sgn * math.ldexp(1.0 + m / 8.0, e)
            bf = (sign << 15) | ((e + 127) << 7) | (m << 4)
        elif mag_code < 96:
            # D=3: 10_se_ee_mm, E = (-1)^se * (4 + ee), 2 mantissa bits
            se = (mag_code >> 4) & 1
            e_val = 4 + ((mag_code >> 2) & 3)
            e = -e_val if se else e_val
            m = mag_code & 3
            v = sgn * math.ldexp(1.0 + m / 4.0, e)
            bf = (sign << 15) | ((e + 127) << 7) | (m << 5)
        else:
            # D=4: 11_se_eee_m, E = (-1)^se * (8 + eee), 1 mantissa bit
            se = (mag_code >> 4) & 1
            e_val = 8 + ((mag_code >> 1) & 7)
            e = -e_val if se else e_val
            m = mag_code & 1
            if se == 0 and e_val == 15 and m == 1:
                v = float("-inf") if sign else float("inf")
                bf = (sign << 15) | 0x7F80
            else:
                v = sgn * math.ldexp(1.0 + m / 2.0, e)
                bf = (sign << 15) | ((e + 127) << 7) | (m << 6)

        vals_f32[code] = v
        bf16_u16[code] = bf

    return vals_f32, bf16_u16


HIF8_TABLE_CPU, HIF8_BF16_BITS_CPU = _build_hif8_tables()
_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_table(device: torch.device) -> torch.Tensor:
    if device not in _TABLE_CACHE:
        _TABLE_CACHE[device] = HIF8_TABLE_CPU.to(device=device)
    return _TABLE_CACHE[device]


def philox_4x32_10_uniform(
    shape: Tuple[int, ...],
    seed: int = 0,
    offset: int = 0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if device is None:
        device = torch.device("cpu")
    numel = math.prod(shape)
    if numel == 0:
        return torch.empty(shape, dtype=torch.float32, device=device)

    n_quads = (numel + 3) // 4
    idx = torch.arange(n_quads, dtype=torch.int64, device=device) + int(offset)
    c0 = idx & 0xFFFFFFFF
    c1 = (idx >> 32) & 0xFFFFFFFF
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)

    k0 = int(seed) & 0xFFFFFFFF
    k1 = (int(seed) >> 32) & 0xFFFFFFFF
    M0, M1 = 0xD2511F53, 0xCD9E8D57
    W0, W1 = 0x9E3779B9, 0xBB67AE85

    for _ in range(10):
        p0 = c0 * M0
        p1 = c2 * M1
        c0 = ((p1 >> 32) & 0xFFFFFFFF) ^ c1 ^ k0
        c1 = p1 & 0xFFFFFFFF
        c2 = ((p0 >> 32) & 0xFFFFFFFF) ^ c3 ^ k1
        c3 = p0 & 0xFFFFFFFF
        k0 = (k0 + W0) & 0xFFFFFFFF
        k1 = (k1 + W1) & 0xFFFFFFFF

    quads = torch.stack([c0, c1, c2, c3], dim=-1).reshape(-1)[:numel]
    u = ((quads >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)
    return u.reshape(shape)


def _encode_exp_mant_to_mag_code(e: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Map integer (e in [-22, 15], valid m) to 7-bit HiF8 magnitude code [1..127]."""
    code = torch.zeros_like(e, dtype=torch.int32)
    # DML: e in [-22, -16]
    dml = (e >= -22) & (e <= -16)
    code = torch.where(dml, e + 23, code)
    # D=0: e == 0
    d0 = (e == 0)
    code = torch.where(d0, 8 + m, code)
    # D=1: e == +-1
    d1 = (e == 1) | (e == -1)
    code = torch.where(d1, 16 + torch.where(e < 0, 8, 0) + m, code)
    # D=2: |e| in [2, 3]
    ae = e.abs()
    d2 = (ae >= 2) & (ae <= 3)
    code = torch.where(d2, 32 + torch.where(e < 0, 16, 0) + ((ae - 2) << 3) + m, code)
    # D=3: |e| in [4, 7]
    d3 = (ae >= 4) & (ae <= 7)
    code = torch.where(d3, 64 + torch.where(e < 0, 16, 0) + ((ae - 4) << 2) + m, code)
    # D=4: |e| in [8, 15]
    d4 = (ae >= 8) & (ae <= 15)
    code = torch.where(d4, 96 + torch.where(e < 0, 16, 0) + ((ae - 8) << 1) + m, code)
    return code


def hif8_quantize(
    x: torch.Tensor,
    scale: Optional[torch.Tensor | float] = None,
    round_mode: str = "rtn",
    seed: int = 0,
    saturate: bool = True,
) -> torch.Tensor:
    """Quantize tensor `x` (optionally divided by `scale`) to uint8 HiF8 codes."""
    if round_mode not in ("rtn", "ta", "sr", "hybrid"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}")

    xf = x.to(torch.float32)
    if scale is not None:
        s = scale if isinstance(scale, torch.Tensor) else torch.tensor(float(scale), device=x.device, dtype=torch.float32)
        xf = xf / s.to(device=x.device, dtype=torch.float32)

    is_nan = torch.isnan(xf)
    is_inf = torch.isinf(xf)
    sign_bit = (torch.signbit(xf) & ~is_nan).to(torch.int32) << 7
    ax = torch.abs(xf)

    # Extract FP32 exponent/fraction via frexp for exact arithmetic matching CUDA
    mant_norm, exp_p1 = torch.frexp(torch.where(torch.isfinite(ax) & (ax > 0), ax, torch.ones_like(ax)))
    # frexp gives mant_norm in [0.5, 1.0), val = mant_norm * 2^exp_p1 = (2*mant_norm) * 2^(exp_p1 - 1)
    e = (exp_p1 - 1).to(torch.int32)
    frac = (2.0 * mant_norm) - 1.0  # in [0, 1)

    # Mantissa bit width M(e)
    ae = e.abs()
    m_bits = torch.where(
        e <= -16,
        torch.zeros_like(e),
        torch.where(ae <= 3, torch.full_like(e, 3), torch.where(ae <= 7, torch.full_like(e, 2), torch.ones_like(e))),
    )

    # Sub-normal underflow (e < -22 -> ax < 2^-22): scale u = ax * 2^22 in [0, 1)
    tiny = (ax > 0) & torch.isfinite(ax) & (e < -22)
    u_tiny = torch.clamp(ax * math.ldexp(1.0, 22), 0.0, 1.0)
    u_norm = frac * torch.ldexp(torch.ones_like(frac), m_bits)
    u = torch.where(tiny, u_tiny, u_norm)
    lo = torch.floor(u)
    rem = u - lo

    if round_mode == "rtn":
        # IEEE round-to-nearest-even (tie at rem == 0.5 rounds to odd lo -> lo + 1)
        round_up = (rem > 0.5) | ((rem == 0.5) & ((lo.to(torch.int32) & 1) == 1))
        # Note for tiny (e < -22): lo == 0 (even), so tie rounds to 0 (rem > 0.5)
        round_up = torch.where(tiny, rem > 0.5, round_up)
    elif round_mode == "ta":
        round_up = rem >= 0.5
    elif round_mode == "sr":
        rand_u = philox_4x32_10_uniform(xf.shape, seed=seed, device=x.device)
        round_up = rand_u < rem
    else:  # hybrid: SR on M <= 2 (|e| >= 4 or DML/tiny), RTN on M == 3 (|e| <= 3)
        rand_u = philox_4x32_10_uniform(xf.shape, seed=seed, device=x.device)
        rtn_up = torch.where(tiny, rem > 0.5, (rem > 0.5) | ((rem == 0.5) & ((lo.to(torch.int32) & 1) == 1)))
        sr_up = rand_u < rem
        round_up = torch.where(m_bits <= 2, sr_up, rtn_up)

    m_round = lo.to(torch.int32) + round_up.to(torch.int32)

    # Tiny handling: 0 -> 0x00 (no -0!), 1 -> 0x01 (with sign)
    tiny_code = torch.where(m_round > 0, sign_bit | 1, torch.zeros_like(sign_bit))

    # Normal / DML carry handling
    max_m = torch.bitwise_left_shift(1, m_bits)
    carry = (~tiny) & (m_round >= max_m)
    e_out = torch.where(carry, e + 1, e)
    m_out = torch.where(carry, torch.zeros_like(m_round), m_round)

    # Overflow handling (e_out > 15 or (e_out == 15 and m_out >= 1))
    overflow = (e_out > 15) | ((e_out == 15) & (m_out >= 1))
    mag_code = _encode_exp_mant_to_mag_code(e_out, m_out)
    finite_code = torch.where(
        overflow,
        torch.full_like(mag_code, 0x6E if saturate else 0x6F),
        mag_code,
    )
    res_code = torch.where(tiny, tiny_code, sign_bit | finite_code)
    res_code = torch.where(ax == 0.0, torch.zeros_like(res_code), res_code)
    res_code = torch.where(is_inf, sign_bit | 0x6F, res_code)
    res_code = torch.where(is_nan, torch.full_like(res_code, 0x80), res_code)
    return res_code.to(torch.uint8)


def hif8_dequantize(
    codes: torch.Tensor,
    scale: Optional[torch.Tensor | float] = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    table = _get_table(codes.device)
    vals = table[codes.to(torch.int64) & 0xFF]
    if scale is not None:
        s = scale if isinstance(scale, torch.Tensor) else torch.tensor(float(scale), device=codes.device, dtype=torch.float32)
        vals = vals * s.to(device=codes.device, dtype=torch.float32)
    return vals.to(out_dtype)


def hif8_quantize_dequantize(
    x: torch.Tensor,
    scale: Optional[torch.Tensor | float] = None,
    round_mode: str = "rtn",
    seed: int = 0,
    saturate: bool = True,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    c = hif8_quantize(x, scale=scale, round_mode=round_mode, seed=seed, saturate=saturate)
    return hif8_dequantize(c, scale=scale, out_dtype=out_dtype or x.dtype)


def hif8_gemm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: Optional[torch.Tensor | float] = None,
    scale_b: Optional[torch.Tensor | float] = None,
    round_mode_a: str = "rtn",
    round_mode_b: str = "rtn",
    seed: int = 0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference HiF8 GEMM C = Q_HiF8(A) @ Q_HiF8(B)^T."""
    a_q = hif8_quantize_dequantize(a, scale=scale_a, round_mode=round_mode_a, seed=seed, out_dtype=torch.float32)
    b_q = hif8_quantize_dequantize(b, scale=scale_b, round_mode=round_mode_b, seed=seed + 1, out_dtype=torch.float32)
    return torch.matmul(a_q, b_q.transpose(-2, -1)).to(out_dtype)


def hif8_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    round_mode_fwd: str = "rtn",
    round_mode_bwd: str = "rtn",
    quantize_grads_hif8: bool = False,
    grad_out: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Reference varlen GQA HiF8 SDPA forward & backward (matching FlashAttention HiF8 quant points).

    q: [total_q, H_q, D], k: [total_k, H_kv, D], v: [total_k, H_kv, D]
    Returns: (out, lse [total_q, H_q], (dQ, dK, dV) or None)
    """
    total_q, H_q, D = q.shape
    H_kv = k.shape[1]
    assert H_q % H_kv == 0
    group_size = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)

    q_q = hif8_quantize_dequantize(q, round_mode=round_mode_fwd, seed=seed, out_dtype=torch.float32)
    k_q = hif8_quantize_dequantize(k, round_mode=round_mode_fwd, seed=seed + 1, out_dtype=torch.float32)
    v_q = hif8_quantize_dequantize(v, round_mode=round_mode_fwd, seed=seed + 2, out_dtype=torch.float32)

    out = torch.zeros((total_q, H_q, D), dtype=torch.float32, device=q.device)
    lse = torch.zeros((total_q, H_q), dtype=torch.float32, device=q.device)

    dq = torch.zeros_like(q_q) if grad_out is not None else None
    dk = torch.zeros_like(k_q) if grad_out is not None else None
    dv = torch.zeros_like(v_q) if grad_out is not None else None
    do_q = (
        hif8_quantize_dequantize(grad_out, round_mode=round_mode_bwd, seed=seed + 3, out_dtype=torch.float32)
        if grad_out is not None
        else None
    )

    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    num_docs = len(cu_q) - 1

    for b in range(num_docs):
        qs, qe = cu_q[b], cu_q[b + 1]
        ks, ke = cu_k[b], cu_k[b + 1]
        lq = qe - qs
        lk = ke - ks
        if lq == 0 or lk == 0:
            continue

        # [H_q, lq, D], [H_q, lk, D] via GQA repeat
        qb = q_q[qs:qe].permute(1, 0, 2)
        kb = k_q[ks:ke].repeat_interleave(group_size, dim=1).permute(1, 0, 2)
        vb = v_q[ks:ke].repeat_interleave(group_size, dim=1).permute(1, 0, 2)

        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale  # [H_q, lq, lk]
        if causal:
            # Standard varlen causal alignment (row i attends to j <= i + (lk - lq) if rectangular, or j <= i)
            qi = torch.arange(lq, device=q.device).unsqueeze(1)
            kj = torch.arange(lk, device=q.device).unsqueeze(0)
            mask = kj > (qi + (lk - lq))
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

        m_row = scores.amax(dim=-1, keepdim=True)
        p_raw = torch.exp(scores - m_row)
        p_sum = p_raw.sum(dim=-1, keepdim=True)
        lse_b = (m_row + torch.log(p_sum.clamp_min(1e-30))).squeeze(-1)  # [H_q, lq]
        p_prob = p_raw / p_sum.clamp_min(1e-30)
        p_hif8 = hif8_quantize_dequantize(p_prob, round_mode=round_mode_fwd, seed=seed + 4, out_dtype=torch.float32)

        ob = torch.matmul(p_hif8, vb)  # [H_q, lq, D]
        out[qs:qe] = ob.permute(1, 0, 2)
        lse[qs:qe] = lse_b.permute(1, 0)

        if grad_out is not None:
            assert do_q is not None and dq is not None and dk is not None and dv is not None
            dob = do_q[qs:qe].permute(1, 0, 2)
            # Recompute P in HiF8 with bwd rounding
            p_bwd = hif8_quantize_dequantize(p_prob, round_mode=round_mode_bwd, seed=seed + 5, out_dtype=torch.float32)
            dvb = torch.matmul(p_bwd.transpose(-2, -1), dob)  # [H_q, lk, D]
            dp = torch.matmul(dob, vb.transpose(-2, -1))      # [H_q, lq, lk]
            delta = (ob * dob).sum(dim=-1, keepdim=True)      # [H_q, lq, 1]
            ds = p_bwd * (dp - delta)
            ds_hif8 = hif8_quantize_dequantize(ds, round_mode=round_mode_bwd, seed=seed + 6, out_dtype=torch.float32)
            dqb = torch.matmul(ds_hif8, kb) * scale           # [H_q, lq, D]
            dkb = torch.matmul(ds_hif8.transpose(-2, -1), qb) * scale  # [H_q, lk, D]

            dq[qs:qe] = dqb.permute(1, 0, 2)
            # Sum across GQA group_size for KV heads
            dk[ks:ke] = dkb.reshape(H_kv, group_size, lk, D).sum(dim=1).permute(1, 0, 2)
            dv[ks:ke] = dvb.reshape(H_kv, group_size, lk, D).sum(dim=1).permute(1, 0, 2)

    out_cast = out.to(q.dtype)
    if grad_out is None:
        return out_cast, lse, None

    assert dq is not None and dk is not None and dv is not None
    if quantize_grads_hif8:
        dq = hif8_quantize_dequantize(dq, round_mode=round_mode_bwd, seed=seed + 7, out_dtype=q.dtype)
        dk = hif8_quantize_dequantize(dk, round_mode=round_mode_bwd, seed=seed + 8, out_dtype=k.dtype)
        dv = hif8_quantize_dequantize(dv, round_mode=round_mode_bwd, seed=seed + 9, out_dtype=v.dtype)
    else:
        dq, dk, dv = dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

    return out_cast, lse, (dq, dk, dv)
