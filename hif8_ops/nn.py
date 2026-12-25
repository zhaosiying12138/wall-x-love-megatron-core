from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ext import get_ext

ROUND_MODE_MAP = {
    "rtn": 0,
    "ta": 1,
    "sr": 2,
    "hybrid": 3,
}

ACT_KIND_MAP = {
    "none": 0,
    "silu": 1,
    "gelu_tanh": 2,
    "gelu": 2,
    "gelu_exact": 3,
}

DTYPE_TO_CODE = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def _resolve_round_mode(mode: str) -> int:
    if mode not in ROUND_MODE_MAP:
        raise ValueError(f"Unsupported HiF8 round_mode={mode!r}, expected one of {tuple(ROUND_MODE_MAP)}")
    return ROUND_MODE_MAP[mode]


def _resolve_out_dtype(dtype: torch.dtype) -> int:
    if dtype not in DTYPE_TO_CODE:
        raise ValueError(f"Unsupported HiF8 float dtype={dtype!r}, expected bf16, fp16, or fp32")
    return DTYPE_TO_CODE[dtype]


@dataclass
class HiF8Config:
    round_mode_fwd: str = "hybrid"
    round_mode_bwd: str = "sr"
    quantize_fwd: bool = True
    quantize_dgrad: bool = True
    quantize_wgrad: bool = True
    quantize_sdpa_grads: bool = False
    scale: float = 1.0
    saturate: bool = True
    cache_weight: bool = False
    seed: int = 0


def hif8_quantize(
    x: torch.Tensor,
    scale: float = 1.0,
    round_mode: str = "hybrid",
    seed: int = 0,
    saturate: bool = True,
) -> torch.Tensor:
    return get_ext().quantize(x, float(scale), _resolve_round_mode(round_mode), int(seed), bool(saturate))


def hif8_quantize_transpose(
    x: torch.Tensor,
    scale: float = 1.0,
    round_mode: str = "hybrid",
    seed: int = 0,
    saturate: bool = True,
) -> torch.Tensor:
    return get_ext().quantize_transpose(x, float(scale), _resolve_round_mode(round_mode), int(seed), bool(saturate))


def hif8_dequantize(
    codes: torch.Tensor,
    scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return get_ext().dequantize(codes, float(scale), _resolve_out_dtype(out_dtype))


def hif8_gemm(
    A_codes: torch.Tensor,
    B_codes: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute C = out_scale * (A_codes @ B_codes^T) + bias on SM120 Tensor Cores."""
    return get_ext().gemm(A_codes, B_codes, bias, float(out_scale), _resolve_out_dtype(out_dtype))


def hif8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    scale_a: float = 1.0,
    scale_b: float = 1.0,
    round_mode_a: str = "hybrid",
    round_mode_b: str = "hybrid",
    seed: int = 0,
    saturate: bool = True,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Quantize A [..., M, K] and B [..., K, N] (or pass uint8 codes) and compute A @ B."""
    if A.dtype == torch.uint8 and B.dtype == torch.uint8:
        Bt = B.transpose(-2, -1).contiguous()
        return hif8_gemm(
            A,
            Bt,
            bias=None,
            out_scale=float(scale_a) * float(scale_b),
            out_dtype=out_dtype or torch.bfloat16,
        )

    dt = out_dtype or A.dtype
    Aq = hif8_quantize(A, scale=scale_a, round_mode=round_mode_a, seed=seed, saturate=saturate)
    if B.dim() == 2:
        Bt_q = hif8_quantize_transpose(
            B, scale=scale_b, round_mode=round_mode_b, seed=seed + 1, saturate=saturate
        )
    else:
        Bt_q = hif8_quantize(
            B.transpose(-2, -1).contiguous(),
            scale=scale_b,
            round_mode=round_mode_b,
            seed=seed + 1,
            saturate=saturate,
        )
    return hif8_gemm(
        Aq,
        Bt_q,
        bias=None,
        out_scale=float(scale_a) * float(scale_b),
        out_dtype=dt,
    )


def hif8_rmsnorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale: float = 1.0,
    round_mode: str = "hybrid",
    seed: int = 0,
    saturate: bool = True,
    return_inv_rms: bool = False,
):
    out, inv_rms = get_ext().rmsnorm_quant(
        x,
        weight,
        float(eps),
        float(scale),
        _resolve_round_mode(round_mode),
        int(seed),
        bool(saturate),
        bool(return_inv_rms),
    )
    if return_inv_rms:
        return out, inv_rms
    return out


def hif8_swiglu_quant(
    x: torch.Tensor,
    scale: float = 1.0,
    round_mode: str = "hybrid",
    seed: int = 0,
    saturate: bool = True,
) -> torch.Tensor:
    return get_ext().swiglu_quant(
        x,
        float(scale),
        _resolve_round_mode(round_mode),
        int(seed),
        bool(saturate),
    )


def hif8_fused_gemm_act_quant(
    A_codes: torch.Tensor,
    B_codes: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_scale: float = 1.0,
    scale_out: float = 1.0,
    act: str = "gelu",
    output_hif8: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    round_mode_out: str = "hybrid",
    seed_out: int = 0,
    saturate_out: bool = True,
) -> torch.Tensor:
    if act not in ACT_KIND_MAP:
        raise ValueError(f"Unsupported act={act!r}, expected one of {tuple(ACT_KIND_MAP)}")
    return get_ext().fused_gemm_act(
        A_codes,
        B_codes,
        bias,
        float(out_scale),
        float(scale_out),
        ACT_KIND_MAP[act],
        bool(output_hif8),
        _resolve_out_dtype(out_dtype),
        _resolve_round_mode(round_mode_out),
        int(seed_out),
        bool(saturate_out),
    )


def hif8_fused_gemm_swiglu_quant(
    A_codes: torch.Tensor,
    W_codes: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_scale: float = 1.0,
    scale_out: float = 1.0,
    round_mode_out: str = "hybrid",
    seed_out: int = 0,
    saturate_out: bool = True,
    bias_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return get_ext().fused_gemm_swiglu_quant(
        A_codes,
        W_codes,
        bias,
        float(out_scale),
        float(scale_out),
        _resolve_round_mode(round_mode_out),
        int(seed_out),
        bool(saturate_out),
        _resolve_out_dtype(bias_dtype),
    )


class _HiF8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cached_wq: Optional[torch.Tensor],
        config: HiF8Config,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        ext = get_ext()
        scale = float(config.scale)
        rm_fwd = _resolve_round_mode(config.round_mode_fwd)
        dt_code = _resolve_out_dtype(x_2d.dtype)

        if config.quantize_fwd:
            xq = ext.quantize(x_2d, scale, rm_fwd, int(config.seed), bool(config.saturate))
            if cached_wq is not None:
                wq = cached_wq
            else:
                wq = ext.quantize(weight, scale, rm_fwd, int(config.seed) + 1, bool(config.saturate))
            y_2d = ext.gemm(xq, wq, bias, scale * scale, dt_code)
        else:
            y_2d = F.linear(x_2d, weight, bias)

        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else x.dtype
        ctx.config = config
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        config: HiF8Config = ctx.config
        ext = get_ext()
        dy_2d = grad_out.reshape(-1, grad_out.size(-1)).contiguous()
        scale = float(config.scale)
        rm_bwd = _resolve_round_mode(config.round_mode_bwd)
        dt_code = _resolve_out_dtype(dy_2d.dtype)

        dx = None
        dw = None
        db = None

        if ctx.needs_input_grad[0]:
            if config.quantize_dgrad:
                dy_q = ext.quantize(dy_2d, scale, rm_bwd, int(config.seed) + 2, bool(config.saturate))
                wt_q = ext.quantize_transpose(
                    weight, scale, rm_bwd, int(config.seed) + 3, bool(config.saturate)
                )
                dx_2d = ext.gemm(dy_q, wt_q, None, scale * scale, dt_code)
            else:
                dx_2d = dy_2d.matmul(weight)
            dx = dx_2d.reshape(ctx.orig_shape)

        if ctx.needs_input_grad[1]:
            if config.quantize_wgrad:
                dy_t_q = ext.quantize_transpose(
                    dy_2d, scale, rm_bwd, int(config.seed) + 4, bool(config.saturate)
                )
                x_t_q = ext.quantize_transpose(
                    x_2d, scale, rm_bwd, int(config.seed) + 5, bool(config.saturate)
                )
                dw = ext.gemm(dy_t_q, x_t_q, None, scale * scale, _resolve_out_dtype(weight.dtype))
            else:
                dw = dy_2d.t().matmul(x_2d).to(weight.dtype)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy_2d.sum(dim=0).to(ctx.bias_dtype)

        return dx, dw, db, None, None


def hif8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    config: Optional[HiF8Config] = None,
    cached_wq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    cfg = config or HiF8Config()
    return _HiF8LinearFn.apply(x, weight, bias, cached_wq, cfg)


class HiF8Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[HiF8Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or HiF8Config()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self._cached_wq: Optional[torch.Tensor] = None
        self._cached_w_version: int = -1
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        self._cached_wq = None
        self._cached_w_version = -1

    def _get_cached_wq(self) -> Optional[torch.Tensor]:
        if not self.config.cache_weight or not self.config.quantize_fwd:
            return None
        if (
            self._cached_wq is not None
            and self._cached_w_version == self.weight._version
            and self._cached_wq.device == self.weight.device
        ):
            return self._cached_wq
        wq = hif8_quantize(
            self.weight.detach(),
            scale=self.config.scale,
            round_mode=self.config.round_mode_fwd,
            seed=self.config.seed + 1,
            saturate=self.config.saturate,
        )
        self._cached_wq = wq
        self._cached_w_version = self.weight._version
        return wq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hif8_linear(
            x,
            self.weight,
            self.bias,
            config=self.config,
            cached_wq=self._get_cached_wq(),
        )


class _HiF8RMSNormLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        proj_weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        config: HiF8Config,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        ext = get_ext()
        scale = float(config.scale)
        rm_fwd = _resolve_round_mode(config.round_mode_fwd)
        dt_code = _resolve_out_dtype(x_2d.dtype)

        xq, inv_rms = ext.rmsnorm_quant(
            x_2d,
            norm_weight,
            float(eps),
            scale,
            rm_fwd,
            int(config.seed),
            bool(config.saturate),
            True,
        )
        wq = ext.quantize(proj_weight, scale, rm_fwd, int(config.seed) + 1, bool(config.saturate))
        y_2d = ext.gemm(xq, wq, bias, scale * scale, dt_code)

        ctx.save_for_backward(x_2d, norm_weight, proj_weight, inv_rms)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else x.dtype
        ctx.eps = float(eps)
        ctx.config = config
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], proj_weight.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, norm_weight, proj_weight, inv_rms = ctx.saved_tensors
        config: HiF8Config = ctx.config
        ext = get_ext()
        dy_2d = grad_out.reshape(-1, grad_out.size(-1)).contiguous()
        scale = float(config.scale)
        rm_bwd = _resolve_round_mode(config.round_mode_bwd)
        dt_code = _resolve_out_dtype(dy_2d.dtype)

        # Gradient w.r.t. normalized input
        if config.quantize_dgrad:
            dy_q = ext.quantize(dy_2d, scale, rm_bwd, int(config.seed) + 2, bool(config.saturate))
            wt_q = ext.quantize_transpose(
                proj_weight, scale, rm_bwd, int(config.seed) + 3, bool(config.saturate)
            )
            d_norm = ext.gemm(dy_q, wt_q, None, scale * scale, dt_code)
        else:
            d_norm = dy_2d.matmul(proj_weight)

        dx_2d, d_norm_w = ext.rmsnorm_bwd(d_norm, x_2d, norm_weight, inv_rms)

        dw_proj = None
        if ctx.needs_input_grad[2]:
            # Recompute normalized x via F.rms_norm or x_2d * inv_rms * norm_weight
            x_norm = (x_2d.float() * inv_rms.unsqueeze(-1)).to(x_2d.dtype) * norm_weight
            if config.quantize_wgrad:
                dy_t_q = ext.quantize_transpose(
                    dy_2d, scale, rm_bwd, int(config.seed) + 4, bool(config.saturate)
                )
                xn_t_q = ext.quantize_transpose(
                    x_norm, scale, rm_bwd, int(config.seed) + 5, bool(config.saturate)
                )
                dw_proj = ext.gemm(dy_t_q, xn_t_q, None, scale * scale, _resolve_out_dtype(proj_weight.dtype))
            else:
                dw_proj = dy_2d.t().matmul(x_norm).to(proj_weight.dtype)

        db = dy_2d.sum(dim=0).to(ctx.bias_dtype) if (ctx.has_bias and ctx.needs_input_grad[3]) else None
        dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            d_norm_w = None
        return dx, d_norm_w, dw_proj, db, None, None


class HiF8RMSNormLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        eps: float = 1e-6,
        config: Optional[HiF8Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.eps = eps
        self.config = config or HiF8Config()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.norm_weight = nn.Parameter(torch.ones((in_features,), **factory_kwargs))
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF8RMSNormLinearFn.apply(
            x, self.norm_weight, self.weight, self.bias, self.eps, self.config
        )


class _HiF8SwiGLULinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_bias: Optional[torch.Tensor],
        config: HiF8Config,
    ) -> torch.Tensor:
        orig_shape = gate_up.shape
        gu_2d = gate_up.reshape(-1, orig_shape[-1]).contiguous()
        ext = get_ext()
        scale = float(config.scale)
        rm_fwd = _resolve_round_mode(config.round_mode_fwd)
        dt_code = _resolve_out_dtype(gu_2d.dtype)

        act_q = ext.swiglu_quant(gu_2d, scale, rm_fwd, int(config.seed), bool(config.saturate))
        wq = ext.quantize(fc2_weight, scale, rm_fwd, int(config.seed) + 1, bool(config.saturate))
        y_2d = ext.gemm(act_q, wq, fc2_bias, scale * scale, dt_code)

        ctx.save_for_backward(gu_2d, fc2_weight)
        ctx.has_bias = fc2_bias is not None
        ctx.bias_dtype = fc2_bias.dtype if fc2_bias is not None else gate_up.dtype
        ctx.config = config
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], fc2_weight.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gu_2d, fc2_weight = ctx.saved_tensors
        config: HiF8Config = ctx.config
        ext = get_ext()
        dy_2d = grad_out.reshape(-1, grad_out.size(-1)).contiguous()
        scale = float(config.scale)
        rm_bwd = _resolve_round_mode(config.round_mode_bwd)
        dt_code = _resolve_out_dtype(dy_2d.dtype)

        if config.quantize_dgrad:
            dy_q = ext.quantize(dy_2d, scale, rm_bwd, int(config.seed) + 2, bool(config.saturate))
            wt_q = ext.quantize_transpose(
                fc2_weight, scale, rm_bwd, int(config.seed) + 3, bool(config.saturate)
            )
            d_act = ext.gemm(dy_q, wt_q, None, scale * scale, dt_code)
        else:
            d_act = dy_2d.matmul(fc2_weight)

        d_gu = ext.swiglu_bwd(d_act, gu_2d).reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None

        dw = None
        if ctx.needs_input_grad[1]:
            H = gu_2d.size(1) // 2
            g = gu_2d[:, :H].float()
            u = gu_2d[:, H:].float()
            act = (F.silu(g) * u).to(gu_2d.dtype)
            if config.quantize_wgrad:
                dy_t_q = ext.quantize_transpose(
                    dy_2d, scale, rm_bwd, int(config.seed) + 4, bool(config.saturate)
                )
                act_t_q = ext.quantize_transpose(
                    act, scale, rm_bwd, int(config.seed) + 5, bool(config.saturate)
                )
                dw = ext.gemm(dy_t_q, act_t_q, None, scale * scale, _resolve_out_dtype(fc2_weight.dtype))
            else:
                dw = dy_2d.t().matmul(act).to(fc2_weight.dtype)

        db = dy_2d.sum(dim=0).to(ctx.bias_dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return d_gu, dw, db, None


class HiF8SwiGLULinear(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        out_features: int,
        bias: bool = False,
        config: Optional[HiF8Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.config = config or HiF8Config()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, hidden_size), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        return _HiF8SwiGLULinearFn.apply(gate_up, self.weight, self.bias, self.config)


class HiF8LinearAct(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        act: str = "gelu",
        bias: bool = True,
        output_hif8: bool = False,
        config: Optional[HiF8Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        if act not in ACT_KIND_MAP:
            raise ValueError(f"Unsupported act={act!r}")
        self.act = act
        self.output_hif8 = output_hif8
        self.config = config or HiF8Config()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        scale = float(self.config.scale)
        xq = hif8_quantize(
            x_2d,
            scale=scale,
            round_mode=self.config.round_mode_fwd,
            seed=self.config.seed,
            saturate=self.config.saturate,
        )
        wq = hif8_quantize(
            self.weight,
            scale=scale,
            round_mode=self.config.round_mode_fwd,
            seed=self.config.seed + 1,
            saturate=self.config.saturate,
        )
        y_2d = hif8_fused_gemm_act_quant(
            xq,
            wq,
            bias=self.bias,
            out_scale=scale * scale,
            scale_out=scale,
            act=self.act,
            output_hif8=self.output_hif8,
            out_dtype=x.dtype,
            round_mode_out=self.config.round_mode_fwd,
            seed_out=self.config.seed + 2,
            saturate_out=self.config.saturate,
        )
        return y_2d.reshape(*orig_shape[:-1], self.weight.size(0))


class _HiF8SDPAVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        causal: bool,
        softmax_scale: float,
        round_mode_fwd: str,
        round_mode_bwd: str,
        quantize_grads_hif8: bool,
        seed: int,
    ) -> torch.Tensor:
        ext = get_ext()
        o, lse = ext.sdpa_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            int(max_seqlen_q),
            bool(causal),
            float(softmax_scale),
            _resolve_round_mode(round_mode_fwd),
            int(seed),
        )
        ctx.save_for_backward(q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = int(max_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.causal = bool(causal)
        ctx.softmax_scale = float(softmax_scale)
        ctx.round_mode_fwd = _resolve_round_mode(round_mode_fwd)
        ctx.round_mode_bwd = _resolve_round_mode(round_mode_bwd)
        ctx.quantize_grads_hif8 = bool(quantize_grads_hif8)
        ctx.seed = int(seed)
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = get_ext().sdpa_varlen_bwd(
            q,
            k,
            v,
            o,
            do,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.causal,
            ctx.softmax_scale,
            ctx.round_mode_fwd,
            ctx.round_mode_bwd,
            ctx.quantize_grads_hif8,
            ctx.seed,
        )
        if not ctx.needs_input_grad[0]:
            dq = None
        if not ctx.needs_input_grad[1]:
            dk = None
        if not ctx.needs_input_grad[2]:
            dv = None
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None


def hif8_sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    config: Optional[HiF8Config] = None,
    round_mode_fwd: Optional[str] = None,
    round_mode_bwd: Optional[str] = None,
    quantize_grads_hif8: Optional[bool] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Holistic SM120 HiFloat8 Varlen GQA FlashAttention forward & backward.
    Supports either packed varlen [total_tokens, H, D] + cu_seqlens (int32)
    or dense 4D [B, S, H, D] inputs (cu_seqlens omitted).
    """
    cfg = config or HiF8Config()
    rm_fwd = round_mode_fwd if round_mode_fwd is not None else cfg.round_mode_fwd
    rm_bwd = round_mode_bwd if round_mode_bwd is not None else cfg.round_mode_bwd
    qg = quantize_grads_hif8 if quantize_grads_hif8 is not None else cfg.quantize_sdpa_grads
    sd = seed if seed is not None else cfg.seed
    sc = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(q.size(-1)))

    dense_4d = False
    if q.dim() == 4:
        dense_4d = True
        B, S_q, H_q, D = q.shape
        _, S_k, H_kv, _ = k.shape
        q_in = q.reshape(B * S_q, H_q, D).contiguous()
        k_in = k.reshape(B * S_k, H_kv, D).contiguous()
        v_in = v.reshape(B * S_k, H_kv, D).contiguous()
        if cu_seqlens_q is None:
            cu_seqlens_q = torch.arange(0, (B + 1) * S_q, S_q, dtype=torch.int32, device=q.device)
        else:
            cu_seqlens_q = cu_seqlens_q.to(torch.int32)
        if cu_seqlens_k is None:
            cu_seqlens_k = torch.arange(0, (B + 1) * S_k, S_k, dtype=torch.int32, device=k.device)
        else:
            cu_seqlens_k = cu_seqlens_k.to(torch.int32)
        if max_seqlen_q is None:
            max_seqlen_q = S_q
        if max_seqlen_k is None:
            max_seqlen_k = S_k
    elif q.dim() == 3:
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError("cu_seqlens_q and cu_seqlens_k are required for 3D packed SDPA")
        cu_seqlens_q = cu_seqlens_q.to(torch.int32)
        cu_seqlens_k = cu_seqlens_k.to(torch.int32)
        q_in, k_in, v_in = q, k, v
        if max_seqlen_q is None:
            max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()) if cu_seqlens_q.numel() > 1 else 0
        if max_seqlen_k is None:
            max_seqlen_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()) if cu_seqlens_k.numel() > 1 else 0
    else:
        raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

    out = _HiF8SDPAVarlenFn.apply(
        q_in,
        k_in,
        v_in,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        bool(causal),
        sc,
        rm_fwd,
        rm_bwd,
        bool(qg),
        int(sd),
    )
    if dense_4d:
        out = out.reshape(B, S_q, H_q, D)
    return out


class HiF8DotProductAttention(nn.Module):
    def __init__(
        self,
        config: Optional[HiF8Config] = None,
        causal: bool = False,
        softmax_scale: Optional[float] = None,
        round_mode_fwd: Optional[str] = None,
        round_mode_bwd: Optional[str] = None,
        quantize_grads_hif8: Optional[bool] = None,
    ):
        super().__init__()
        self.config = config or HiF8Config()
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.round_mode_fwd = round_mode_fwd
        self.round_mode_bwd = round_mode_bwd
        self.quantize_grads_hif8 = quantize_grads_hif8

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        causal: Optional[bool] = None,
        softmax_scale: Optional[float] = None,
    ) -> torch.Tensor:
        return hif8_sdpa_varlen(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=self.causal if causal is None else causal,
            softmax_scale=self.softmax_scale if softmax_scale is None else softmax_scale,
            config=self.config,
            round_mode_fwd=self.round_mode_fwd,
            round_mode_bwd=self.round_mode_bwd,
            quantize_grads_hif8=self.quantize_grads_hif8,
        )
