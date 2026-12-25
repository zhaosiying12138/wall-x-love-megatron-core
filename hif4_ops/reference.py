"""Strict CANN-specification pure-PyTorch reference for HiFloat4 (HiF4).

Ground truth implementation following:
- Block size G = 64 along the inner / reduction dimension (4.5 bits/element):
  - 32 bytes S1P2 payload (64 x 4-bit nibbles, low nibble = even idx, high nibble = odd idx)
  - 4 bytes (uint32 stored in int32 container) metadata:
      [7:0]   L1 scale: E6M2 unsigned float (bias=48, no subnormals; 0x00 -> 2^-48, 0xFF -> NaN)
      [15:8]  L2 micro-exponents (E1_8): 8 x 1-bit for 8-element subgroups
      [31:16] L3 micro-exponents (E1_16): 16 x 1-bit for 4-element subgroups
- Optional 2D (64x64) quadtree quantization for symmetric weight scaling.
- Optional block-64 Sylvester Randomized Hadamard Transform (H_64 / sqrt(64)).
- Reference HiF4 linear GEMM and fused norm/activation + HiF4 quantize operations.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _build_e6m2_table() -> torch.Tensor:
    codes = torch.arange(256, dtype=torch.int64)
    exp = (codes >> 2).to(torch.float64) - 48.0
    mant = 1.0 + (codes & 3).to(torch.float64) * 0.25
    vals = torch.ldexp(mant, exp.to(torch.int32))
    vals = vals.to(torch.float32)
    vals[255] = float("nan")
    return vals


E6M2_TABLE_CPU: torch.Tensor = _build_e6m2_table()
E6M2_THRESH_CPU: torch.Tensor = 1.75 * E6M2_TABLE_CPU[:255]

_TABLE_CACHE: dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_H64_CACHE: dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_e6m2_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _TABLE_CACHE:
        _TABLE_CACHE[device] = (
            E6M2_TABLE_CPU.to(device=device),
            E6M2_THRESH_CPU.to(device=device),
        )
    return _TABLE_CACHE[device]


def e6m2_to_float(code: torch.Tensor) -> torch.Tensor:
    """Decode E6M2 uint8/int32 codes [0..255] to exact FP32 scales."""
    table, _ = _get_e6m2_tables(code.device)
    return table[code.to(torch.int64) & 0xFF]


def float_to_e6m2_ceil(
    amax: torch.Tensor,
    has_nan: torch.Tensor,
    has_inf: Optional[torch.Tensor] = None,
    nan_on_inf: bool = False,
) -> torch.Tensor:
    """Select smallest E6M2 code in [0x00, 0xFE] with amax <= 1.75 * S_L1(code).

    0x00 is chosen for amax == 0 or 0 < amax <= 1.75 * 2^-48.
    0xFE is chosen for finite overflow (or Inf when nan_on_inf=False).
    0xFF is chosen for NaN (or Inf when nan_on_inf=True).
    """
    _, thresh = _get_e6m2_tables(amax.device)
    amax_f32 = amax.to(torch.float32).contiguous()
    flat = amax_f32.reshape(-1)
    # searchsorted(..., right=False): first index i where thresh[i] >= flat
    codes = torch.searchsorted(thresh, flat, right=False).clamp(0, 254).reshape(amax.shape)
    is_nan = has_nan
    if nan_on_inf and has_inf is not None:
        is_nan = is_nan | has_inf
    codes = torch.where(is_nan, torch.full_like(codes, 255), codes)
    return codes.to(torch.int32)


def philox_4x32_10_uniform(
    shape: Tuple[int, ...],
    seed: int = 0,
    offset: int = 0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Stateless Philox-4x32-10 PRNG producing FP32 uniform values in [0, 1)."""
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

    M0 = 0xD2511F53
    M1 = 0xCD9E8D57
    W0 = 0x9E3779B9
    W1 = 0xBB67AE85

    for _ in range(10):
        p0 = c0 * M0
        hi0 = (p0 >> 32) & 0xFFFFFFFF
        lo0 = p0 & 0xFFFFFFFF

        p1 = c2 * M1
        hi1 = (p1 >> 32) & 0xFFFFFFFF
        lo1 = p1 & 0xFFFFFFFF

        nc0 = hi1 ^ c1 ^ k0
        nc1 = lo1
        nc2 = hi0 ^ c3 ^ k1
        nc3 = lo0

        c0, c1, c2, c3 = nc0, nc1, nc2, nc3
        k0 = (k0 + W0) & 0xFFFFFFFF
        k1 = (k1 + W1) & 0xFFFFFFFF

    quads = torch.stack([c0, c1, c2, c3], dim=-1).reshape(-1)[:numel]
    # Use top 24 bits -> exact dyadic rational in [0, 1)
    u = ((quads >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)
    return u.reshape(shape)


def hif4_quantize_1d(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize tensor `x` along its last dimension into 64-element HiF4 blocks.

    Returns:
        payload: uint8 tensor of shape (*x.shape[:-1], ceil(cols / 64), 32)
        meta: int32 tensor (uint32 bit container) of shape (*x.shape[:-1], ceil(cols / 64))
        cols: original last-dimension size
    """
    if round_mode not in ("rtn", "sr"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}; expected 'rtn' or 'sr'.")
    if x.ndim < 1:
        raise ValueError("Input must have at least 1 dimension.")

    orig_shape = x.shape
    cols = orig_shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    num_blocks = (cols + 63) // 64
    cols_pad = num_blocks * 64

    x_2d = x.reshape(rows, cols).to(torch.float32)
    if cols_pad > cols:
        pad = torch.zeros((rows, cols_pad - cols), dtype=torch.float32, device=x.device)
        x_pad = torch.cat([x_2d, pad], dim=1)
        valid_mask = torch.cat(
            [
                torch.ones((rows, cols), dtype=torch.bool, device=x.device),
                torch.zeros((rows, cols_pad - cols), dtype=torch.bool, device=x.device),
            ],
            dim=1,
        )
    else:
        x_pad = x_2d
        valid_mask = torch.ones((rows, cols_pad), dtype=torch.bool, device=x.device)

    # Reshape into [rows, num_blocks, 64]
    xb = x_pad.reshape(rows, num_blocks, 64)
    vb = valid_mask.reshape(rows, num_blocks, 64)

    # Detect NaN/Inf only over valid elements
    has_nan = (torch.isnan(xb) & vb).any(dim=-1)
    has_inf = (torch.isinf(xb) & vb).any(dim=-1)

    # Exclude padding and NaNs from amax; keep Inf if nan_on_inf=False so it maps to 0xFE
    abs_x = torch.where(vb & ~torch.isnan(xb), torch.abs(xb), torch.zeros_like(xb))
    amax_64 = abs_x.amax(dim=-1)

    l1_code = float_to_e6m2_ceil(amax_64, has_nan=has_nan, has_inf=has_inf, nan_on_inf=nan_on_inf)
    s_l1 = e6m2_to_float(l1_code)  # [rows, num_blocks]

    # L2 micro-exponents (8 x 8 elements)
    xb_8 = abs_x.reshape(rows, num_blocks, 8, 8)
    amax_8 = xb_8.amax(dim=-1)
    e2 = (amax_8 <= (0.875 * s_l1.unsqueeze(-1))).to(torch.int32)  # [rows, num_blocks, 8]

    # L3 micro-exponents (16 x 4 elements)
    xb_4 = abs_x.reshape(rows, num_blocks, 16, 4)
    amax_4 = xb_4.amax(dim=-1)
    e2_for_4 = e2.repeat_interleave(2, dim=-1)  # [rows, num_blocks, 16]
    s2 = torch.where(e2_for_4.bool(), 0.5 * s_l1.unsqueeze(-1), s_l1.unsqueeze(-1))
    e3 = (amax_4 <= (0.875 * s2)).to(torch.int32)  # [rows, num_blocks, 16]

    # Element-wise effective scale
    s_micro = (e2_for_4 + e3).repeat_interleave(4, dim=-1)  # [rows, num_blocks, 64]
    micro_mult = torch.where(
        s_micro == 0,
        torch.ones_like(xb),
        torch.where(s_micro == 1, torch.full_like(xb, 0.5), torch.full_like(xb, 0.25)),
    )
    delta = s_l1.unsqueeze(-1) * micro_mult  # [rows, num_blocks, 64]

    # If L1 == 0xFF (NaN), payload values are zeroed cleanly (decode sees 0xFF -> NaN)
    is_nan_blk = (l1_code == 255).unsqueeze(-1)
    safe_delta = torch.where(is_nan_blk, torch.ones_like(delta), delta)

    abs_y = torch.abs(xb) / safe_delta
    a_val = torch.clamp(4.0 * abs_y, max=7.0)
    a_val = torch.where(vb & ~is_nan_blk, a_val, torch.zeros_like(a_val))

    if round_mode == "rtn":
        mag = torch.round(a_val).to(torch.int32)
    else:
        u = philox_4x32_10_uniform(xb.shape, seed=seed, offset=0, device=x.device)
        lo = torch.floor(a_val)
        frac = a_val - lo
        mag = (lo + (u < frac).to(torch.float32)).to(torch.int32).clamp(0, 7)

    sign = ((xb < 0) & (mag > 0) & vb & ~is_nan_blk).to(torch.int32)
    nibble = ((sign << 3) | mag).to(torch.uint8)  # [rows, num_blocks, 64]

    # Pack 2 nibbles per byte: even -> low nibble, odd -> high nibble
    nibble_pairs = nibble.reshape(rows, num_blocks, 32, 2)
    payload_2d = (nibble_pairs[..., 0] & 0x0F) | ((nibble_pairs[..., 1] & 0x0F) << 4)

    # Pack metadata into uint32 (stored in int32)
    l2_bits = (e2 << torch.arange(8, dtype=torch.int32, device=x.device)).sum(dim=-1)
    l3_bits = (e3 << torch.arange(16, dtype=torch.int32, device=x.device)).sum(dim=-1)
    meta_2d = (l1_code & 0xFF) | ((l2_bits & 0xFF) << 8) | ((l3_bits & 0xFFFF) << 16)

    out_prefix = orig_shape[:-1]
    payload = payload_2d.reshape(*out_prefix, num_blocks, 32)
    meta = meta_2d.to(torch.int32).reshape(*out_prefix, num_blocks)
    return payload, meta, cols


def hif4_dequantize_1d(
    payload: torch.Tensor,
    meta: torch.Tensor,
    cols: Optional[int] = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize 1D HiF4 blocks back to FP32/BF16/FP16."""
    prefix = payload.shape[:-2]
    num_blocks = payload.shape[-2]
    cols_pad = num_blocks * 64
    if cols is None:
        cols = cols_pad

    rows = payload.numel() // (num_blocks * 32) if num_blocks > 0 else 0
    pay_2d = payload.reshape(rows, num_blocks, 32).to(torch.int32)
    meta_2d = meta.reshape(rows, num_blocks).to(torch.int64)

    # Unpack nibbles
    lo_nib = pay_2d & 0x0F
    hi_nib = (pay_2d >> 4) & 0x0F
    nibs = torch.stack([lo_nib, hi_nib], dim=-1).reshape(rows, num_blocks, 64)

    sign = torch.where((nibs >> 3) != 0, -1.0, 1.0).to(torch.float32)
    mag = (nibs & 0x7).to(torch.float32)
    q = sign * (mag * 0.25)

    l1_code = (meta_2d & 0xFF).to(torch.int32)
    s_l1 = e6m2_to_float(l1_code)  # [rows, num_blocks]

    l2_bits = (meta_2d >> 8) & 0xFF
    l3_bits = (meta_2d >> 16) & 0xFFFF
    e2 = ((l2_bits.unsqueeze(-1) >> torch.arange(8, dtype=torch.int64, device=payload.device)) & 1).to(torch.int32)
    e3 = ((l3_bits.unsqueeze(-1) >> torch.arange(16, dtype=torch.int64, device=payload.device)) & 1).to(torch.int32)

    s_micro = (e2.repeat_interleave(2, dim=-1) + e3).repeat_interleave(4, dim=-1)
    micro_mult = torch.where(
        s_micro == 0,
        torch.ones_like(q),
        torch.where(s_micro == 1, torch.full_like(q, 0.5), torch.full_like(q, 0.25)),
    )

    # NaN propagation: s_l1 is NaN when l1_code == 0xFF; in IEEE, NaN * 0 == NaN.
    out_pad = (s_l1.unsqueeze(-1) * micro_mult) * q
    out_flat = out_pad.reshape(rows, cols_pad)[:, :cols]
    return out_flat.reshape(*prefix, cols).to(out_dtype)


def hif4_quantize_dequantize_1d(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    payload, meta, cols = hif4_quantize_1d(x, round_mode=round_mode, seed=seed, nan_on_inf=nan_on_inf)
    return hif4_dequantize_1d(payload, meta, cols=cols, out_dtype=out_dtype or x.dtype)


def hif4_quantize_2d(
    w: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Optional 2D (64x64) hierarchical quadtree HiF4 quantize-dequantize for weights.

    Shared L1 E6M2 per (64, 64) tile, L2 1-bit per (8, 8) sub-tile, L3 1-bit per (4, 4) sub-tile.
    Produces symmetric W_hat shared identically across forward and backward.
    """
    if w.ndim != 2:
        raise ValueError(f"hif4_quantize_2d expects 2D weight tensor, got shape {tuple(w.shape)}")
    M, N = w.shape
    M_pad = ((M + 63) // 64) * 64
    N_pad = ((N + 63) // 64) * 64
    tm = M_pad // 64
    tn = N_pad // 64

    w_f32 = w.to(torch.float32)
    w_pad = torch.zeros((M_pad, N_pad), dtype=torch.float32, device=w.device)
    w_pad[:M, :N] = w_f32
    valid = torch.zeros((M_pad, N_pad), dtype=torch.bool, device=w.device)
    valid[:M, :N] = True

    # [tm, 64, tn, 64] -> [tm, tn, 64, 64]
    tiles = w_pad.reshape(tm, 64, tn, 64).permute(0, 2, 1, 3).contiguous()
    v_tiles = valid.reshape(tm, 64, tn, 64).permute(0, 2, 1, 3).contiguous()

    has_nan = (torch.isnan(tiles) & v_tiles).any(dim=(-2, -1))
    has_inf = (torch.isinf(tiles) & v_tiles).any(dim=(-2, -1))
    abs_t = torch.where(v_tiles & ~torch.isnan(tiles), torch.abs(tiles), torch.zeros_like(tiles))

    amax_64x64 = abs_t.amax(dim=(-2, -1))
    l1_code = float_to_e6m2_ceil(amax_64x64, has_nan=has_nan, has_inf=has_inf, nan_on_inf=nan_on_inf)
    s_l1 = e6m2_to_float(l1_code)  # [tm, tn]

    # L2: (8, 8) sub-tiles -> [tm, tn, 8, 8, 8, 8]
    abs_8 = abs_t.reshape(tm, tn, 8, 8, 8, 8).permute(0, 1, 2, 4, 3, 5)
    amax_8x8 = abs_8.amax(dim=(-2, -1))  # [tm, tn, 8, 8]
    e2 = amax_8x8 <= (0.875 * s_l1.unsqueeze(-1).unsqueeze(-1))

    # L3: (4, 4) sub-tiles -> [tm, tn, 16, 16, 4, 4]
    abs_4 = abs_t.reshape(tm, tn, 16, 4, 16, 4).permute(0, 1, 2, 4, 3, 5)
    amax_4x4 = abs_4.amax(dim=(-2, -1))  # [tm, tn, 16, 16]
    e2_up = e2.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    s2 = torch.where(e2_up, 0.5 * s_l1.unsqueeze(-1).unsqueeze(-1), s_l1.unsqueeze(-1).unsqueeze(-1))
    e3 = amax_4x4 <= (0.875 * s2)

    s_micro = (e2_up.to(torch.int32) + e3.to(torch.int32))
    s_micro_elem = s_micro.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)  # [tm, tn, 64, 64]

    micro_mult = torch.where(
        s_micro_elem == 0,
        torch.ones_like(tiles),
        torch.where(s_micro_elem == 1, torch.full_like(tiles, 0.5), torch.full_like(tiles, 0.25)),
    )
    delta = s_l1.unsqueeze(-1).unsqueeze(-1) * micro_mult
    is_nan_blk = (l1_code == 255).unsqueeze(-1).unsqueeze(-1)
    safe_delta = torch.where(is_nan_blk, torch.ones_like(delta), delta)

    a_val = torch.clamp(4.0 * (torch.abs(tiles) / safe_delta), max=7.0)
    a_val = torch.where(v_tiles & ~is_nan_blk, a_val, torch.zeros_like(a_val))

    if round_mode == "rtn":
        mag = torch.round(a_val)
    elif round_mode == "sr":
        u = philox_4x32_10_uniform(tiles.shape, seed=seed, offset=0, device=w.device)
        lo = torch.floor(a_val)
        mag = torch.clamp(lo + (u < (a_val - lo)).to(torch.float32), max=7.0)
    else:
        raise ValueError(f"Unsupported round_mode={round_mode!r}")

    sign = torch.where((tiles < 0) & (mag > 0), -1.0, 1.0)
    q = sign * (mag * 0.25)
    deq_tiles = torch.where(is_nan_blk, torch.full_like(tiles, float("nan")), delta * q)
    deq = deq_tiles.permute(0, 2, 1, 3).reshape(M_pad, N_pad)[:M, :N]
    return deq.to(out_dtype or w.dtype)


def sylvester_hadamard_64(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct normalized 64x64 Sylvester Hadamard matrix H_64 / sqrt(64)."""
    if device is None:
        device = torch.device("cpu")
    key = (device, dtype)
    if key in _H64_CACHE:
        return _H64_CACHE[key]
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / 8.0).to(dtype)
    _H64_CACHE[key] = h
    return h


def rht_64(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    seed: int = 0,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply block-64 Randomized Hadamard Transform (or its inverse) along last dim.

    Forward:  y_blk = (x_blk * signs) @ (H_64 / 8)
    Inverse:  x_blk = (y_blk @ (H_64 / 8)) * signs
    Padding [cols, cols_pad) is zeroed and sliced back cleanly on output.
    """
    orig_shape = x.shape
    cols = orig_shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    num_blocks = (cols + 63) // 64
    cols_pad = num_blocks * 64

    x_2d = x.reshape(rows, cols).to(torch.float32)
    if cols_pad > cols:
        x_pad = F.pad(x_2d, (0, cols_pad - cols))
    else:
        x_pad = x_2d

    if signs is None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        s = (torch.randint(0, 2, (64,), generator=g, dtype=torch.int32) * 2 - 1).to(
            device=x.device, dtype=torch.float32
        )
    else:
        s = signs.to(device=x.device, dtype=torch.float32).reshape(64)

    h = sylvester_hadamard_64(device=x.device, dtype=torch.float32)
    xb = x_pad.reshape(rows, num_blocks, 64)
    if not inverse:
        yb = torch.matmul(xb * s, h)
    else:
        yb = torch.matmul(xb, h) * s

    out = yb.reshape(rows, cols_pad)[:, :cols]
    return out.reshape(*orig_shape).to(x.dtype)


def hif4_gemm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    round_mode_a: str = "rtn",
    round_mode_b: str = "rtn",
    seed: int = 0,
    weight_2d: bool = False,
    rht_a: bool = False,
    rht_b: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference HiF4 GEMM: C = Q(A) @ Q(B)^T where A is [M, K] and B is [N, K]."""
    a_work = a.to(torch.float32)
    b_work = b.to(torch.float32)

    if rht_a or rht_b:
        cols = a_work.shape[-1]
        cols_pad = ((cols + 63) // 64) * 64
        if cols_pad > cols:
            if rht_a and rht_b:
                a_work = F.pad(a_work, (0, cols_pad - cols))
                b_work = F.pad(b_work, (0, cols_pad - cols))
            else:
                raise ValueError("rht_a and rht_b must match for valid orthogonal cancellation in GEMM.")
        if rht_a:
            a_work = rht_64(a_work, signs=rht_signs, seed=seed)
        if rht_b:
            b_work = rht_64(b_work, signs=rht_signs, seed=seed)

    a_q = hif4_quantize_dequantize_1d(a_work, round_mode=round_mode_a, seed=seed, out_dtype=torch.float32)
    if weight_2d:
        b_q = hif4_quantize_2d(b_work, round_mode=round_mode_b, seed=seed + 1, out_dtype=torch.float32)
    else:
        b_q = hif4_quantize_dequantize_1d(b_work, round_mode=round_mode_b, seed=seed + 1, out_dtype=torch.float32)

    c = torch.matmul(a_q, b_q.transpose(-2, -1))
    return c.to(out_dtype)


def hif4_rmsnorm_quant_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    round_mode: str = "rtn",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x_f32 * inv_rms) * weight.to(torch.float32)
    return hif4_quantize_1d(y, round_mode=round_mode, seed=seed)


def hif4_layernorm_quant_ref(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float = 1e-5,
    round_mode: str = "rtn",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    x_f32 = x.to(torch.float32)
    mean = x_f32.mean(dim=-1, keepdim=True)
    var = (x_f32 - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (x_f32 - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.to(torch.float32)
    if bias is not None:
        y = y + bias.to(torch.float32)
    return hif4_quantize_1d(y, round_mode=round_mode, seed=seed)


def hif4_silu_quant_ref(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    y = F.silu(x.to(torch.float32))
    return hif4_quantize_1d(y, round_mode=round_mode, seed=seed)


def hif4_swiglu_quant_ref(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    gate, up = x.to(torch.float32).chunk(2, dim=-1)
    y = F.silu(gate) * up
    return hif4_quantize_1d(y, round_mode=round_mode, seed=seed)


def hif4_gelu_quant_ref(
    x: torch.Tensor,
    approximate: str = "tanh",
    round_mode: str = "rtn",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    y = F.gelu(x.to(torch.float32), approximate=approximate)
    return hif4_quantize_1d(y, round_mode=round_mode, seed=seed)
