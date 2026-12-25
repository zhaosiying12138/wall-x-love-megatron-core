"""Standalone SM120 HiFloat4 (HiF4) CUDA/PTX Operator Library."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._ext import get_ext
from . import reference
from .nn import (
    HiF4Config,
    HiF4GELU,
    HiF4GELULinear,
    HiF4LayerNorm,
    HiF4Linear,
    HiF4LinearAct,
    HiF4MLP,
    HiF4RMSNormLinear,
    HiF4SiLU,
    HiF4SwiGLU,
    HiF4SwiGLULinear,
    _get_rht_signs,
    _resolve_gemm_mode,
)


def hif4_quantize(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize tensor along last dimension into 64-element HiF4 blocks."""
    if round_mode not in ("rtn", "sr"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}")
    cols = x.shape[-1]
    if x.is_cuda:
        payload, meta = get_ext().quantize_1d(x, round_mode == "sr", int(seed), bool(nan_on_inf))
        return payload, meta, cols
    return reference.hif4_quantize_1d(x, round_mode=round_mode, seed=seed, nan_on_inf=nan_on_inf)


def hif4_quantize_transpose(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Fused transpose + HiF4 quantize of 2D tensor x[R, C] -> x^T[C, ceil(R/64)]."""
    if round_mode not in ("rtn", "sr"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}")
    if x.ndim != 2:
        raise ValueError(f"hif4_quantize_transpose expects 2D tensor, got shape {tuple(x.shape)}")
    rows = x.shape[0]
    if x.is_cuda:
        payload_t, meta_t = get_ext().quantize_transpose(x, round_mode == "sr", int(seed), bool(nan_on_inf))
        return payload_t, meta_t, rows
    return reference.hif4_quantize_1d(x.t().contiguous(), round_mode=round_mode, seed=seed, nan_on_inf=nan_on_inf)


def hif4_fused_rht_quant(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Fused block-64 RHT + HiF4 quantize in a single kernel (zero BF16 HBM intermediate)."""
    if round_mode not in ("rtn", "sr"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}")
    cols = x.shape[-1]
    if x.is_cuda:
        s = _get_rht_signs(x.device, seed) if signs is None else signs.to(device=x.device, dtype=torch.float32)
        payload, meta = get_ext().fused_rht_quant(x, s, round_mode == "sr", int(seed), bool(nan_on_inf))
        return payload, meta, cols
    cols_pad = ((cols + 63) // 64) * 64
    xr = reference.rht_64(torch.nn.functional.pad(x, (0, cols_pad - cols)), signs=signs, seed=seed)
    return reference.hif4_quantize_1d(xr, round_mode=round_mode, seed=seed, nan_on_inf=nan_on_inf)


def hif4_fused_rht_quant_transpose(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Fused block-64 RHT + transpose + HiF4 quantize for 2D tensor x[R, C]."""
    if round_mode not in ("rtn", "sr"):
        raise ValueError(f"Unsupported round_mode={round_mode!r}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(x.shape)}")
    rows = x.shape[0]
    if x.is_cuda:
        s = _get_rht_signs(x.device, seed) if signs is None else signs.to(device=x.device, dtype=torch.float32)
        pay_t, meta_t = get_ext().fused_rht_quant_transpose(x, s, round_mode == "sr", int(seed), bool(nan_on_inf))
        return pay_t, meta_t, rows
    rows_pad = ((rows + 63) // 64) * 64
    xr = reference.rht_64(torch.nn.functional.pad(x.t().contiguous(), (0, rows_pad - rows)), signs=signs, seed=seed)
    return reference.hif4_quantize_1d(xr, round_mode=round_mode, seed=seed, nan_on_inf=nan_on_inf)


def hif4_dequantize(
    payload: torch.Tensor,
    meta: torch.Tensor,
    cols: Optional[int] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize HiF4 blocks back to BF16/FP16/FP32."""
    cols_arg = -1 if cols is None else int(cols)
    if payload.is_cuda:
        return get_ext().dequantize(payload, meta, cols_arg, dtype)
    return reference.hif4_dequantize_1d(payload, meta, cols=cols, out_dtype=dtype)


def hif4_rht64(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    seed: int = 0,
    out_cols: Optional[int] = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Block-64 Sylvester Randomized Hadamard Transform (H_64 / sqrt(64))."""
    if x.is_cuda:
        s = _get_rht_signs(x.device, seed) if signs is None else signs.to(device=x.device, dtype=torch.float32)
        oc = x.shape[-1] if out_cols is None else int(out_cols)
        return get_ext().rht64(x, s, oc, bool(inverse))
    if out_cols is not None and out_cols > x.shape[-1]:
        x = torch.nn.functional.pad(x, (0, out_cols - x.shape[-1]))
    return reference.rht_64(x, signs=signs, seed=seed, inverse=inverse)


def hif4_gemm(
    a_payload: torch.Tensor,
    a_meta: torch.Tensor,
    b_payload: torch.Tensor,
    b_meta: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    gemm_mode: str = "auto",
) -> torch.Tensor:
    """Low-level SM120 HiF4 GEMM computing A @ B^T from packed HiF4 blocks."""
    mode_id = _resolve_gemm_mode(gemm_mode)
    return get_ext().gemm(a_payload, a_meta, b_payload, b_meta, bias, out_dtype, mode_id)


def hif4_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_b: bool = False,
    round_mode_a: str = "rtn",
    round_mode_b: str = "rtn",
    seed: int = 0,
    rht: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    gemm_mode: str = "auto",
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """High-level 2D or batched (..., M, K) @ (..., K, N) [or (..., N, K)^T] HiF4 matmul."""
    dtype = out_dtype or a.dtype
    if not a.is_cuda:
        b_work = b if transpose_b else b.transpose(-2, -1).contiguous()
        return reference.hif4_gemm_ref(
            a, b_work, round_mode_a=round_mode_a, round_mode_b=round_mode_b,
            seed=seed, rht_a=rht, rht_b=rht, rht_signs=rht_signs, out_dtype=dtype,
        )

    ext = get_ext()
    mode_id = _resolve_gemm_mode(gemm_mode)
    b_t = b if transpose_b else b.transpose(-2, -1).contiguous()

    if a.ndim < 2 or b_t.ndim < 2:
        raise ValueError("hif4_matmul requires >= 2D tensors")

    K = a.shape[-1]
    M = a.shape[-2]
    N = b_t.shape[-2]
    if b_t.shape[-1] != K:
        raise ValueError(f"Inner dimension mismatch: {a.shape} vs {b.shape} (transpose_b={transpose_b})")

    if a.ndim == 2 and b_t.ndim == 2:
        if rht:
            signs = _get_rht_signs(a.device, seed) if rht_signs is None else rht_signs.to(a.device, torch.float32)
            a_pay, a_meta = ext.fused_rht_quant(a, signs, round_mode_a == "sr", seed, False)
            if not transpose_b:
                b_pay, b_meta = ext.fused_rht_quant_transpose(b, signs, round_mode_b == "sr", seed + 1, False)
            else:
                b_pay, b_meta = ext.fused_rht_quant(b_t, signs, round_mode_b == "sr", seed + 1, False)
        else:
            a_pay, a_meta = ext.quantize_1d(a, round_mode_a == "sr", seed, False)
            if not transpose_b:
                b_pay, b_meta = ext.quantize_transpose(b, round_mode_b == "sr", seed + 1, False)
            else:
                b_pay, b_meta = ext.quantize_1d(b_t, round_mode_b == "sr", seed + 1, False)
        return ext.gemm(a_pay, a_meta, b_pay, b_meta, None, dtype, mode_id)

    lead_a = a.shape[:-2]
    lead_b = b_t.shape[:-2]
    lead_out = torch.broadcast_shapes(lead_a, lead_b)
    a_exp = a.expand(*lead_out, M, K).reshape(-1, M, K).contiguous()
    b_exp = b_t.expand(*lead_out, N, K).reshape(-1, N, K).contiguous()

    if rht:
        signs = _get_rht_signs(a.device, seed) if rht_signs is None else rht_signs.to(a.device, torch.float32)
        a_pay, a_meta = ext.fused_rht_quant(a_exp, signs, round_mode_a == "sr", seed, False)
        b_pay, b_meta = ext.fused_rht_quant(b_exp, signs, round_mode_b == "sr", seed + 1, False)
    else:
        a_pay, a_meta = ext.quantize_1d(a_exp, round_mode_a == "sr", seed, False)
        b_pay, b_meta = ext.quantize_1d(b_exp, round_mode_b == "sr", seed + 1, False)
    c_3d = ext.gemm(a_pay, a_meta, b_pay, b_meta, None, dtype, mode_id)
    return c_3d.reshape(*lead_out, M, N)


def hif4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    config: Optional[HiF4Config] = None,
) -> torch.Tensor:
    """Functional HiF4 linear Y = X @ W^T + b with full autograd support."""
    from .nn import _HiF4LinearFn
    cfg = config or HiF4Config()
    return _HiF4LinearFn.apply(x, weight, bias, cfg, [0], {}, None)


def hif4_fused_rmsnorm_linear(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    config: Optional[HiF4Config] = None,
) -> torch.Tensor:
    """Holistic single-kernel RMSNorm + HiF4 quantize + SM120 GEMM."""
    from .nn import _HiF4RMSNormLinearFn
    cfg = config or HiF4Config()
    return _HiF4RMSNormLinearFn.apply(x, norm_weight, weight, bias, float(eps), cfg, [0])


def hif4_fused_swiglu_linear(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    config: Optional[HiF4Config] = None,
) -> torch.Tensor:
    """Holistic single-kernel SwiGLU + HiF4 quantize + SM120 GEMM."""
    from .nn import _HiF4SwiGLULinearFn
    cfg = config or HiF4Config()
    return _HiF4SwiGLULinearFn.apply(gate_up, weight, bias, cfg, [0], {}, None)


def hif4_fused_gelu_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    approximate: str = "tanh",
    config: Optional[HiF4Config] = None,
) -> torch.Tensor:
    """Holistic single-kernel GELU + HiF4 quantize + SM120 GEMM."""
    from .nn import _HiF4GELULinearFn
    cfg = config or HiF4Config()
    return _HiF4GELULinearFn.apply(x, weight, bias, approximate, cfg, [0], {}, None)


def hif4_fused_linear_act(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: str = "gelu",
    output_hif4: bool = False,
    config: Optional[HiF4Config] = None,
):
    """Holistic SM120 HiF4 GEMM + FP32-register epilogue activation (+ optional direct HiF4 output)."""
    from .nn import _EPILOGUE_ACT_MAP, _HiF4LinearActFn
    cfg = config or HiF4Config()
    if output_hif4:
        ext = get_ext()
        act_id = _EPILOGUE_ACT_MAP[activation]
        K = x.shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        stoch = (cfg.round_mode_fwd == "sr")
        a_pay, a_meta = ext.quantize_1d(x_2d, stoch, cfg.seed, cfg.nan_on_inf)
        b_pay, b_meta = ext.quantize_1d(weight, stoch, cfg.seed, cfg.nan_on_inf)
        _, c_pay, c_meta = ext.fused_gemm_act(
            a_pay, a_meta, b_pay, b_meta, bias, act_id, True,
            stoch, cfg.seed + 1, cfg.nan_on_inf, x.dtype
        )
        return c_pay.reshape(*x.shape[:-1], c_pay.shape[-2], 32), c_meta.reshape(*x.shape[:-1], c_meta.shape[-1]), weight.shape[0]
    return _HiF4LinearActFn.apply(x, weight, bias, activation, cfg, [0])


def hif4_fused_gemm_act_quant(
    a_payload: torch.Tensor,
    a_meta: torch.Tensor,
    b_payload: torch.Tensor,
    b_meta: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: str = "gelu",
    round_mode_out: str = "rtn",
    seed_out: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Low-level holistic GEMM + bias + epilogue activation -> direct packed HiF4 output."""
    from .nn import _EPILOGUE_ACT_MAP
    act_id = _EPILOGUE_ACT_MAP[activation]
    _, c_pay, c_meta = get_ext().fused_gemm_act(
        a_payload, a_meta, b_payload, b_meta, bias, act_id, True,
        round_mode_out == "sr", int(seed_out), bool(nan_on_inf), torch.bfloat16
    )
    return c_pay, c_meta, b_payload.shape[0]


def hif4_fused_gemm_swiglu_quant(
    a_payload: torch.Tensor,
    a_meta: torch.Tensor,
    w_fc1_payload: torch.Tensor,
    w_fc1_meta: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    round_mode_out: str = "rtn",
    seed_out: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Holistic paired-N GEMM(fc1) + SwiGLU -> direct packed HiF4 output (zero [M, 2H] BF16 HBM!)."""
    c_pay, c_meta = get_ext().fused_gemm_swiglu_quant(
        a_payload, a_meta, w_fc1_payload, w_fc1_meta, bias,
        round_mode_out == "sr", int(seed_out), bool(nan_on_inf)
    )
    return c_pay, c_meta, w_fc1_payload.shape[0] // 2


def hif4_rmsnorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if x.is_cuda:
        pay, meta, _ = get_ext().rmsnorm_quant(
            x, weight, float(eps), round_mode == "sr", int(seed), bool(nan_on_inf), False
        )
        return pay, meta, x.shape[-1]
    return reference.hif4_rmsnorm_quant_ref(x, weight, eps=eps, round_mode=round_mode, seed=seed)


def hif4_layernorm_quant(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if x.is_cuda:
        pay, meta, _, _ = get_ext().layernorm_quant(
            x, weight, bias, float(eps), round_mode == "sr", int(seed), bool(nan_on_inf), False
        )
        return pay, meta, x.shape[-1]
    return reference.hif4_layernorm_quant_ref(x, weight, bias, eps=eps, round_mode=round_mode, seed=seed)


def hif4_silu_quant(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if x.is_cuda:
        pay, meta = get_ext().silu_quant(x, round_mode == "sr", int(seed), bool(nan_on_inf))
        return pay, meta, x.shape[-1]
    return reference.hif4_silu_quant_ref(x, round_mode=round_mode, seed=seed)


def hif4_swiglu_quant(
    x: torch.Tensor,
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if x.is_cuda:
        pay, meta = get_ext().swiglu_quant(x, round_mode == "sr", int(seed), bool(nan_on_inf))
        return pay, meta, x.shape[-1] // 2
    return reference.hif4_swiglu_quant_ref(x, round_mode=round_mode, seed=seed)


def hif4_gelu_quant(
    x: torch.Tensor,
    approximate: str = "tanh",
    round_mode: str = "rtn",
    seed: int = 0,
    nan_on_inf: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if x.is_cuda:
        pay, meta = get_ext().gelu_quant(
            x, approximate == "tanh", round_mode == "sr", int(seed), bool(nan_on_inf)
        )
        return pay, meta, x.shape[-1]
    return reference.hif4_gelu_quant_ref(x, approximate=approximate, round_mode=round_mode, seed=seed)


__all__ = [
    "HiF4Config",
    "HiF4Linear",
    "HiF4RMSNormLinear",
    "HiF4SwiGLULinear",
    "HiF4GELULinear",
    "HiF4LinearAct",
    "HiF4MLP",
    "HiF4LayerNorm",
    "HiF4SiLU",
    "HiF4SwiGLU",
    "HiF4GELU",
    "hif4_quantize",
    "hif4_quantize_transpose",
    "hif4_fused_rht_quant",
    "hif4_fused_rht_quant_transpose",
    "hif4_dequantize",
    "hif4_rht64",
    "hif4_gemm",
    "hif4_matmul",
    "hif4_linear",
    "hif4_fused_rmsnorm_linear",
    "hif4_fused_swiglu_linear",
    "hif4_fused_gelu_linear",
    "hif4_fused_linear_act",
    "hif4_fused_gemm_act_quant",
    "hif4_fused_gemm_swiglu_quant",
    "hif4_rmsnorm_quant",
    "hif4_layernorm_quant",
    "hif4_silu_quant",
    "hif4_swiglu_quant",
    "hif4_gelu_quant",
    "reference",
]
