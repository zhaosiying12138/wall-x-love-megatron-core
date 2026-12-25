"""PyTorch autograd Functions and nn.Module wrappers for SM120 HiFloat4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ext import get_ext
from . import reference as _ref


_GEMM_MODE_MAP = {
    "auto": 0,
    "s4_karatsuba": 1,
    "bf16_tc": 2,
}

_RHT_SIGNS_CACHE: dict[Tuple[torch.device, int], torch.Tensor] = {}


def _get_rht_signs(device: torch.device, seed: int) -> torch.Tensor:
    key = (device, int(seed))
    if key not in _RHT_SIGNS_CACHE:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        s = (torch.randint(0, 2, (64,), generator=g, dtype=torch.int32) * 2 - 1).to(
            device=device, dtype=torch.float32
        )
        _RHT_SIGNS_CACHE[key] = s
    return _RHT_SIGNS_CACHE[key]


def _resolve_gemm_mode(gemm_mode: str) -> int:
    if gemm_mode not in _GEMM_MODE_MAP:
        raise ValueError(f"Unknown gemm_mode={gemm_mode!r}; expected one of {tuple(_GEMM_MODE_MAP)}")
    return _GEMM_MODE_MAP[gemm_mode]


def _next_seed(base_seed: int, step_counter: list[int]) -> int:
    step_counter[0] += 1
    return (base_seed + step_counter[0] * 0x9E3779B9) & 0x7FFFFFFFFFFFFFFF


@dataclass
class HiF4Config:
    round_mode_fwd: str = "rtn"
    round_mode_bwd: str = "rtn"
    rht_fwd: bool = False
    rht_dgrad: bool = False
    rht_wgrad: bool = False
    weight_2d: bool = False
    quantize_fwd: bool = True
    quantize_dgrad: bool = True
    quantize_wgrad: bool = True
    gemm_mode: str = "auto"
    seed: int = 2026
    nan_on_inf: bool = False
    cache_weight: bool = False
    single_kernel_fusion: str = "always"  # "always", "auto" (N<=128 -> 1-kernel, else *_quant+gemm), "never"


class _HiF4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cfg: HiF4Config,
        rng_state: list[int],
        weight_cache: dict,
        is_first_microbatch: Optional[bool],
    ) -> torch.Tensor:
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        out_dtype = x.dtype
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        if cfg.quantize_fwd:
            stoch_fwd = (cfg.round_mode_fwd == "sr")
            seed_a = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
            seed_b = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed

            if cfg.rht_fwd:
                signs = _get_rht_signs(x.device, cfg.seed)
                a_pay, a_meta = ext.fused_rht_quant(x_2d, signs, stoch_fwd, seed_a, cfg.nan_on_inf)
            else:
                a_pay, a_meta = ext.quantize_1d(x_2d, stoch_fwd, seed_a, cfg.nan_on_inf)

            use_cache = cfg.cache_weight and (not cfg.rht_fwd) and (not cfg.weight_2d)
            w_ver = weight._version
            if (
                use_cache
                and is_first_microbatch is False
                and weight_cache.get("fwd_ver") == w_ver
                and "w_pay" in weight_cache
            ):
                b_pay, b_meta = weight_cache["w_pay"], weight_cache["w_meta"]
            else:
                w_src = weight
                if cfg.weight_2d:
                    w_src = _ref.hif4_quantize_2d(
                        weight, round_mode=cfg.round_mode_fwd, seed=seed_b, nan_on_inf=cfg.nan_on_inf, out_dtype=weight.dtype
                    )
                if cfg.rht_fwd:
                    signs = _get_rht_signs(x.device, cfg.seed)
                    b_pay, b_meta = ext.fused_rht_quant(w_src, signs, stoch_fwd, seed_b, cfg.nan_on_inf)
                else:
                    b_pay, b_meta = ext.quantize_1d(w_src, stoch_fwd, seed_b, cfg.nan_on_inf)
                if use_cache:
                    weight_cache["fwd_ver"] = w_ver
                    weight_cache["w_pay"] = b_pay
                    weight_cache["w_meta"] = b_meta

            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, out_dtype, mode_id)
        else:
            y_2d = F.linear(x_2d, weight.to(out_dtype), bias.to(out_dtype) if bias is not None else None)

        ctx.save_for_backward(x, weight, bias)
        ctx.cfg = cfg
        ctx.rng_state = rng_state
        ctx.weight_cache = weight_cache
        ctx.is_first_microbatch = is_first_microbatch
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        rng_state: list[int] = ctx.rng_state
        weight_cache: dict = ctx.weight_cache
        is_first_microbatch: Optional[bool] = ctx.is_first_microbatch
        ext = get_ext()

        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        M = dy_2d.shape[0]
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_bwd = (cfg.round_mode_bwd == "sr")

        dx = None
        dw = None
        db = None

        if ctx.needs_input_grad[0]:
            if cfg.quantize_dgrad:
                seed_dy = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                seed_wt = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                w_src = weight
                if cfg.weight_2d:
                    w_src = _ref.hif4_quantize_2d(
                        weight, round_mode=cfg.round_mode_fwd, seed=cfg.seed, nan_on_inf=cfg.nan_on_inf, out_dtype=weight.dtype
                    )

                if cfg.rht_dgrad:
                    signs = _get_rht_signs(x.device, cfg.seed + 17)
                    dy_pay, dy_meta = ext.fused_rht_quant(dy_2d, signs, stoch_bwd, seed_dy, cfg.nan_on_inf)
                    wt_pay, wt_meta = ext.fused_rht_quant_transpose(w_src, signs, stoch_bwd, seed_wt, cfg.nan_on_inf)
                else:
                    dy_pay, dy_meta = ext.quantize_1d(dy_2d, stoch_bwd, seed_dy, cfg.nan_on_inf)
                    use_cache = cfg.cache_weight and (not cfg.weight_2d)
                    w_ver = weight._version
                    if (
                        use_cache
                        and is_first_microbatch is False
                        and weight_cache.get("bwd_ver") == w_ver
                        and "wt_pay" in weight_cache
                    ):
                        wt_pay, wt_meta = weight_cache["wt_pay"], weight_cache["wt_meta"]
                    else:
                        wt_pay, wt_meta = ext.quantize_transpose(w_src, stoch_bwd, seed_wt, cfg.nan_on_inf)
                        if use_cache:
                            weight_cache["bwd_ver"] = w_ver
                            weight_cache["wt_pay"] = wt_pay
                            weight_cache["wt_meta"] = wt_meta

                dx_2d = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, x.dtype, mode_id)
            else:
                dx_2d = torch.matmul(dy_2d.to(x.dtype), weight.to(x.dtype))
            dx = dx_2d.reshape(ctx.orig_shape)

        if ctx.needs_input_grad[1]:
            if cfg.quantize_wgrad:
                seed_dyt = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                seed_xt = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                if cfg.rht_wgrad:
                    signs = _get_rht_signs(x.device, cfg.seed + 31)
                    dyt_pay, dyt_meta = ext.fused_rht_quant_transpose(dy_2d, signs, stoch_bwd, seed_dyt, cfg.nan_on_inf)
                    xt_pay, xt_meta = ext.fused_rht_quant_transpose(x_2d, signs, stoch_bwd, seed_xt, cfg.nan_on_inf)
                else:
                    dyt_pay, dyt_meta = ext.quantize_transpose(dy_2d, stoch_bwd, seed_dyt, cfg.nan_on_inf)
                    xt_pay, xt_meta = ext.quantize_transpose(x_2d, stoch_bwd, seed_xt, cfg.nan_on_inf)
                dw = ext.gemm(dyt_pay, dyt_meta, xt_pay, xt_meta, None, weight.dtype, mode_id)
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), x_2d.to(weight.dtype))

        if bias is not None and ctx.needs_input_grad[2]:
            db = dy_2d.sum(dim=0).to(bias.dtype)

        return dx, dw, db, None, None, None, None


class HiF4Linear(nn.Module):
    """Drop-in HiFloat4 linear layer supporting arbitrary leading dims, RHT, SR, 2D weight, and weight caching."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or HiF4Config()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._rng_state = [0]
        self._weight_cache: dict = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1.0 / (fan_in ** 0.5) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        is_first_microbatch: Optional[bool] = None,
    ) -> torch.Tensor:
        return _HiF4LinearFn.apply(
            x, self.weight, self.bias, self.config, self._rng_state, self._weight_cache, is_first_microbatch
        )


# -----------------------------------------------------------------------------
# Fused Norm / Activation + HiF4 Autograd Wrappers
# -----------------------------------------------------------------------------
class _HiF4RMSNormLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        cfg: HiF4Config,
        rng_state: list[int],
    ) -> torch.Tensor:
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        stoch_fwd = (cfg.round_mode_fwd == "sr")
        seed_a = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
        seed_b = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed

        b_pay, b_meta = ext.quantize_1d(weight, stoch_fwd, seed_b, cfg.nan_on_inf)
        use_1k = (cfg.single_kernel_fusion == "always") or (
            cfg.single_kernel_fusion == "auto" and weight.shape[0] <= 128
        )
        if use_1k:
            y_2d, inv_rms = ext.fused_rmsnorm_gemm(
                x_2d, norm_weight, b_pay, b_meta, bias, eps, stoch_fwd, seed_a, cfg.nan_on_inf, mode_id, True
            )
        else:
            a_pay, a_meta, inv_rms = ext.rmsnorm_quant(
                x_2d, norm_weight, eps, stoch_fwd, seed_a, cfg.nan_on_inf, True
            )
            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, x.dtype, mode_id)

        ctx.save_for_backward(x, norm_weight, inv_rms, weight, bias)
        ctx.cfg = cfg
        ctx.rng_state = rng_state
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, norm_weight, inv_rms, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        rng_state: list[int] = ctx.rng_state
        ext = get_ext()

        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_bwd = (cfg.round_mode_bwd == "sr")

        # Recompute post-norm activation only if needed for dW
        if ctx.needs_input_grad[2]:
            norm_x_2d = (x_2d.to(torch.float32) * inv_rms.unsqueeze(-1) * norm_weight.to(torch.float32)).to(x.dtype)
            if cfg.quantize_wgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dyt_pay, dyt_meta = ext.quantize_transpose(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                xt_pay, xt_meta = ext.quantize_transpose(norm_x_2d, stoch_bwd, s2, cfg.nan_on_inf)
                dw = ext.gemm(dyt_pay, dyt_meta, xt_pay, xt_meta, None, weight.dtype, mode_id)
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), norm_x_2d.to(weight.dtype))
        else:
            dw = None

        # d_norm_x = dY @ W
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            if cfg.quantize_dgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dy_pay, dy_meta = ext.quantize_1d(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                wt_pay, wt_meta = ext.quantize_transpose(weight, stoch_bwd, s2, cfg.nan_on_inf)
                d_norm_x = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, x.dtype, mode_id)
            else:
                d_norm_x = torch.matmul(dy_2d.to(x.dtype), weight.to(x.dtype))
            dx_2d, d_norm_w = ext.rmsnorm_bwd(d_norm_x, x_2d, norm_weight, inv_rms)
            dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
            d_nw = d_norm_w if ctx.needs_input_grad[1] else None
        else:
            dx = None
            d_nw = None

        db = dy_2d.sum(dim=0).to(bias.dtype) if (bias is not None and ctx.needs_input_grad[3]) else None
        return dx, d_nw, dw, db, None, None, None


class HiF4RMSNormLinear(nn.Module):
    """Fused RMSNorm + HiF4 quantization + SM120 HiF4 GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        eps: float = 1e-6,
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.config = config or HiF4Config()
        self.norm_weight = nn.Parameter(torch.ones((in_features,), device=device, dtype=dtype))
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._rng_state = [0]
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF4RMSNormLinearFn.apply(
            x, self.norm_weight, self.weight, self.bias, self.eps, self.config, self._rng_state
        )


class _HiF4LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, round_mode, seed, nan_on_inf):
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        stoch = (round_mode == "sr")
        pay, meta, mean_buf, inv_std_buf = ext.layernorm_quant(
            x_2d, weight, bias, eps, stoch, seed, nan_on_inf, True
        )
        out = ext.dequantize(pay, meta, K, x.dtype).reshape(orig_shape)
        ctx.save_for_backward(x, weight, bias, mean_buf, inv_std_buf)
        ctx.orig_shape = orig_shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, bias, mean_buf, inv_std_buf = ctx.saved_tensors
        ext = get_ext()
        K = ctx.orig_shape[-1]
        dx_2d, dw, db = ext.layernorm_bwd(
            grad_out.reshape(-1, K).contiguous(),
            x.reshape(-1, K).contiguous(),
            weight,
            bias is not None,
            mean_buf,
            inv_std_buf,
        )
        return (
            dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
            dw if (weight is not None and ctx.needs_input_grad[1]) else None,
            db if (bias is not None and ctx.needs_input_grad[2]) else None,
            None, None, None, None,
        )


class HiF4LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5, elementwise_affine: bool = True,
                 round_mode: str = "rtn", seed: int = 2026, device=None, dtype=torch.bfloat16):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.round_mode = round_mode
        self.seed = seed
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones((normalized_shape,), device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros((normalized_shape,), device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF4LayerNormFn.apply(x, self.weight, self.bias, self.eps, self.round_mode, self.seed, False)


class _HiF4SiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, round_mode, seed, nan_on_inf):
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        pay, meta = ext.silu_quant(x.reshape(-1, K).contiguous(), round_mode == "sr", seed, nan_on_inf)
        out = ext.dequantize(pay, meta, K, x.dtype).reshape(orig_shape)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return get_ext().silu_bwd(grad_out, x), None, None, None


class HiF4SiLU(nn.Module):
    def __init__(self, round_mode: str = "rtn", seed: int = 2026):
        super().__init__()
        self.round_mode = round_mode
        self.seed = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF4SiLUFn.apply(x, self.round_mode, self.seed, False)


class _HiF4SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, round_mode, seed, nan_on_inf):
        ext = get_ext()
        orig_shape = x.shape
        H = orig_shape[-1] // 2
        pay, meta = ext.swiglu_quant(x.reshape(-1, 2 * H).contiguous(), round_mode == "sr", seed, nan_on_inf)
        out = ext.dequantize(pay, meta, H, x.dtype).reshape(*orig_shape[:-1], H)
        ctx.save_for_backward(x)
        ctx.orig_shape = orig_shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        H = ctx.orig_shape[-1] // 2
        dx = get_ext().swiglu_bwd(grad_out.reshape(-1, H).contiguous(), x.reshape(-1, 2 * H).contiguous())
        return dx.reshape(ctx.orig_shape), None, None, None


class HiF4SwiGLU(nn.Module):
    def __init__(self, round_mode: str = "rtn", seed: int = 2026):
        super().__init__()
        self.round_mode = round_mode
        self.seed = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF4SwiGLUFn.apply(x, self.round_mode, self.seed, False)


class _HiF4GELUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, approximate, round_mode, seed, nan_on_inf):
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        approx_tanh = (approximate == "tanh")
        pay, meta = ext.gelu_quant(x.reshape(-1, K).contiguous(), approx_tanh, round_mode == "sr", seed, nan_on_inf)
        out = ext.dequantize(pay, meta, K, x.dtype).reshape(orig_shape)
        ctx.save_for_backward(x)
        ctx.approx_tanh = approx_tanh
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return get_ext().gelu_bwd(grad_out, x, ctx.approx_tanh), None, None, None, None


class HiF4GELU(nn.Module):
    def __init__(self, approximate: str = "tanh", round_mode: str = "rtn", seed: int = 2026):
        super().__init__()
        self.approximate = approximate
        self.round_mode = round_mode
        self.seed = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HiF4GELUFn.apply(x, self.approximate, self.round_mode, self.seed, False)


# -----------------------------------------------------------------------------
# Holistic Single-Kernel Compound Activation + Linear Modules
# -----------------------------------------------------------------------------
class _HiF4SwiGLULinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cfg: HiF4Config,
        rng_state: list[int],
        weight_cache: dict,
        is_first_microbatch: Optional[bool],
    ) -> torch.Tensor:
        ext = get_ext()
        orig_shape = gate_up.shape
        H = orig_shape[-1] // 2
        x_2d = gate_up.reshape(-1, 2 * H).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_fwd = (cfg.round_mode_fwd == "sr")
        seed_a = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
        seed_b = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed

        use_cache = cfg.cache_weight
        w_ver = weight._version
        if (
            use_cache
            and is_first_microbatch is False
            and weight_cache.get("fwd_ver") == w_ver
            and "w_pay" in weight_cache
        ):
            b_pay, b_meta = weight_cache["w_pay"], weight_cache["w_meta"]
        else:
            b_pay, b_meta = ext.quantize_1d(weight, stoch_fwd, seed_b, cfg.nan_on_inf)
            if use_cache:
                weight_cache["fwd_ver"] = w_ver
                weight_cache["w_pay"] = b_pay
                weight_cache["w_meta"] = b_meta

        use_1k = (cfg.single_kernel_fusion == "always") or (
            cfg.single_kernel_fusion == "auto" and weight.shape[0] <= 128
        )
        if use_1k:
            y_2d = ext.fused_swiglu_gemm(
                x_2d, b_pay, b_meta, bias, stoch_fwd, seed_a, cfg.nan_on_inf, mode_id
            )
        else:
            a_pay, a_meta = ext.swiglu_quant(x_2d, stoch_fwd, seed_a, cfg.nan_on_inf)
            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, gate_up.dtype, mode_id)

        ctx.save_for_backward(gate_up, weight, bias)
        ctx.cfg = cfg
        ctx.rng_state = rng_state
        ctx.weight_cache = weight_cache
        ctx.is_first_microbatch = is_first_microbatch
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        rng_state: list[int] = ctx.rng_state
        weight_cache: dict = ctx.weight_cache
        is_first_microbatch: Optional[bool] = ctx.is_first_microbatch
        ext = get_ext()

        N, H = weight.shape
        x_2d = gate_up.reshape(-1, 2 * H).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_bwd = (cfg.round_mode_bwd == "sr")

        d_gate_up = None
        dw = None
        db = None

        if ctx.needs_input_grad[0]:
            if cfg.quantize_dgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dy_pay, dy_meta = ext.quantize_1d(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                use_cache = cfg.cache_weight
                w_ver = weight._version
                if (
                    use_cache
                    and is_first_microbatch is False
                    and weight_cache.get("bwd_ver") == w_ver
                    and "wt_pay" in weight_cache
                ):
                    wt_pay, wt_meta = weight_cache["wt_pay"], weight_cache["wt_meta"]
                else:
                    wt_pay, wt_meta = ext.quantize_transpose(weight, stoch_bwd, s2, cfg.nan_on_inf)
                    if use_cache:
                        weight_cache["bwd_ver"] = w_ver
                        weight_cache["wt_pay"] = wt_pay
                        weight_cache["wt_meta"] = wt_meta
                d_act = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, gate_up.dtype, mode_id)
            else:
                d_act = torch.matmul(dy_2d.to(gate_up.dtype), weight.to(gate_up.dtype))
            d_gate_up = ext.swiglu_bwd(d_act, x_2d).reshape(ctx.orig_shape)

        if ctx.needs_input_grad[1]:
            g, u = x_2d.float().chunk(2, dim=-1)
            act_2d = (F.silu(g) * u).to(gate_up.dtype)
            if cfg.quantize_wgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dyt_pay, dyt_meta = ext.quantize_transpose(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                at_pay, at_meta = ext.quantize_transpose(act_2d, stoch_bwd, s2, cfg.nan_on_inf)
                dw = ext.gemm(dyt_pay, dyt_meta, at_pay, at_meta, None, weight.dtype, mode_id)
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), act_2d.to(weight.dtype))

        if bias is not None and ctx.needs_input_grad[2]:
            db = dy_2d.sum(dim=0).to(bias.dtype)

        return d_gate_up, dw, db, None, None, None, None


class HiF4SwiGLULinear(nn.Module):
    """Single-kernel holistic SwiGLU(gate_up) + HiF4 quantize + SM120 GEMM."""

    def __init__(
        self,
        hidden_features: int,
        out_features: int,
        bias: bool = False,
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.config = config or HiF4Config()
        self.weight = nn.Parameter(torch.empty((out_features, hidden_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._rng_state = [0]
        self._weight_cache: dict = {}
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, gate_up: torch.Tensor, is_first_microbatch: Optional[bool] = None) -> torch.Tensor:
        return _HiF4SwiGLULinearFn.apply(
            gate_up, self.weight, self.bias, self.config, self._rng_state, self._weight_cache, is_first_microbatch
        )


class _HiF4GELULinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        approximate: str,
        cfg: HiF4Config,
        rng_state: list[int],
        weight_cache: dict,
        is_first_microbatch: Optional[bool],
    ) -> torch.Tensor:
        ext = get_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_fwd = (cfg.round_mode_fwd == "sr")
        seed_a = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
        seed_b = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
        approx_tanh = (approximate == "tanh")

        use_cache = cfg.cache_weight
        w_ver = weight._version
        if (
            use_cache
            and is_first_microbatch is False
            and weight_cache.get("fwd_ver") == w_ver
            and "w_pay" in weight_cache
        ):
            b_pay, b_meta = weight_cache["w_pay"], weight_cache["w_meta"]
        else:
            b_pay, b_meta = ext.quantize_1d(weight, stoch_fwd, seed_b, cfg.nan_on_inf)
            if use_cache:
                weight_cache["fwd_ver"] = w_ver
                weight_cache["w_pay"] = b_pay
                weight_cache["w_meta"] = b_meta

        use_1k = (cfg.single_kernel_fusion == "always") or (
            cfg.single_kernel_fusion == "auto" and weight.shape[0] <= 128
        )
        if use_1k:
            y_2d = ext.fused_gelu_gemm(
                x_2d, b_pay, b_meta, bias, approx_tanh, stoch_fwd, seed_a, cfg.nan_on_inf, mode_id
            )
        else:
            a_pay, a_meta = ext.gelu_quant(x_2d, approx_tanh, stoch_fwd, seed_a, cfg.nan_on_inf)
            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, x.dtype, mode_id)

        ctx.save_for_backward(x, weight, bias)
        ctx.approximate = approximate
        ctx.approx_tanh = approx_tanh
        ctx.cfg = cfg
        ctx.rng_state = rng_state
        ctx.weight_cache = weight_cache
        ctx.is_first_microbatch = is_first_microbatch
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        rng_state: list[int] = ctx.rng_state
        weight_cache: dict = ctx.weight_cache
        is_first_microbatch: Optional[bool] = ctx.is_first_microbatch
        ext = get_ext()

        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_bwd = (cfg.round_mode_bwd == "sr")

        dx = None
        dw = None
        db = None

        if ctx.needs_input_grad[0]:
            if cfg.quantize_dgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dy_pay, dy_meta = ext.quantize_1d(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                use_cache = cfg.cache_weight
                w_ver = weight._version
                if (
                    use_cache
                    and is_first_microbatch is False
                    and weight_cache.get("bwd_ver") == w_ver
                    and "wt_pay" in weight_cache
                ):
                    wt_pay, wt_meta = weight_cache["wt_pay"], weight_cache["wt_meta"]
                else:
                    wt_pay, wt_meta = ext.quantize_transpose(weight, stoch_bwd, s2, cfg.nan_on_inf)
                    if use_cache:
                        weight_cache["bwd_ver"] = w_ver
                        weight_cache["wt_pay"] = wt_pay
                        weight_cache["wt_meta"] = wt_meta
                d_act = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, x.dtype, mode_id)
            else:
                d_act = torch.matmul(dy_2d.to(x.dtype), weight.to(x.dtype))
            dx = ext.gelu_bwd(d_act, x_2d, ctx.approx_tanh).reshape(ctx.orig_shape)

        if ctx.needs_input_grad[1]:
            act_2d = F.gelu(x_2d.float(), approximate=ctx.approximate).to(x.dtype)
            if cfg.quantize_wgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dyt_pay, dyt_meta = ext.quantize_transpose(dy_2d, stoch_bwd, s1, cfg.nan_on_inf)
                at_pay, at_meta = ext.quantize_transpose(act_2d, stoch_bwd, s2, cfg.nan_on_inf)
                dw = ext.gemm(dyt_pay, dyt_meta, at_pay, at_meta, None, weight.dtype, mode_id)
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), act_2d.to(weight.dtype))

        if bias is not None and ctx.needs_input_grad[2]:
            db = dy_2d.sum(dim=0).to(bias.dtype)

        return dx, dw, db, None, None, None, None, None


class HiF4GELULinear(nn.Module):
    """Single-kernel holistic GELU(x) + HiF4 quantize + SM120 GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        approximate: str = "tanh",
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.approximate = approximate
        self.config = config or HiF4Config()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._rng_state = [0]
        self._weight_cache: dict = {}
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, is_first_microbatch: Optional[bool] = None) -> torch.Tensor:
        return _HiF4GELULinearFn.apply(
            x, self.weight, self.bias, self.approximate, self.config, self._rng_state, self._weight_cache, is_first_microbatch
        )


_EPILOGUE_ACT_MAP = {
    "none": 0,
    "silu": 1,
    "gelu_tanh": 2,
    "gelu": 2,
    "gelu_exact": 3,
}


class _HiF4LinearActFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        act_name: str,
        cfg: HiF4Config,
        rng_state: list[int],
    ) -> torch.Tensor:
        ext = get_ext()
        if act_name not in _EPILOGUE_ACT_MAP:
            raise ValueError(f"Unsupported activation={act_name!r}")
        act_id = _EPILOGUE_ACT_MAP[act_name]
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        stoch_fwd = (cfg.round_mode_fwd == "sr")
        seed_a = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed
        seed_b = _next_seed(cfg.seed, rng_state) if stoch_fwd else cfg.seed

        a_pay, a_meta = ext.quantize_1d(x_2d, stoch_fwd, seed_a, cfg.nan_on_inf)
        b_pay, b_meta = ext.quantize_1d(weight, stoch_fwd, seed_b, cfg.nan_on_inf)
        y_2d, _, _ = ext.fused_gemm_act(
            a_pay, a_meta, b_pay, b_meta, bias, act_id, False, False, 0, cfg.nan_on_inf, x.dtype
        )

        ctx.save_for_backward(x, weight, bias)
        ctx.act_id = act_id
        ctx.cfg = cfg
        ctx.rng_state = rng_state
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        rng_state: list[int] = ctx.rng_state
        ext = get_ext()
        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)
        stoch_fwd = (cfg.round_mode_fwd == "sr")
        stoch_bwd = (cfg.round_mode_bwd == "sr")

        # Recompute pre-activation linear output for exact epilogue derivative
        a_pay, a_meta = ext.quantize_1d(x_2d, False, cfg.seed, cfg.nan_on_inf)
        b_pay, b_meta = ext.quantize_1d(weight, False, cfg.seed, cfg.nan_on_inf)
        z_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, x.dtype, mode_id)

        if ctx.act_id == 1:
            dz_2d = ext.silu_bwd(dy_2d, z_2d)
        elif ctx.act_id == 2:
            dz_2d = ext.gelu_bwd(dy_2d, z_2d, True)
        elif ctx.act_id == 3:
            dz_2d = ext.gelu_bwd(dy_2d, z_2d, False)
        else:
            dz_2d = dy_2d

        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            if cfg.quantize_dgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dz_pay, dz_meta = ext.quantize_1d(dz_2d, stoch_bwd, s1, cfg.nan_on_inf)
                wt_pay, wt_meta = ext.quantize_transpose(weight, stoch_bwd, s2, cfg.nan_on_inf)
                dx = ext.gemm(dz_pay, dz_meta, wt_pay, wt_meta, None, x.dtype, mode_id).reshape(ctx.orig_shape)
            else:
                dx = torch.matmul(dz_2d.to(x.dtype), weight.to(x.dtype)).reshape(ctx.orig_shape)

        if ctx.needs_input_grad[1]:
            if cfg.quantize_wgrad:
                s1 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                s2 = _next_seed(cfg.seed, rng_state) if stoch_bwd else cfg.seed
                dzt_pay, dzt_meta = ext.quantize_transpose(dz_2d, stoch_bwd, s1, cfg.nan_on_inf)
                xt_pay, xt_meta = ext.quantize_transpose(x_2d, stoch_bwd, s2, cfg.nan_on_inf)
                dw = ext.gemm(dzt_pay, dzt_meta, xt_pay, xt_meta, None, weight.dtype, mode_id)
            else:
                dw = torch.matmul(dz_2d.t().to(weight.dtype), x_2d.to(weight.dtype))

        if bias is not None and ctx.needs_input_grad[2]:
            db = dz_2d.sum(dim=0).to(bias.dtype)

        return dx, dw, db, None, None, None


class HiF4LinearAct(nn.Module):
    """Fused HiF4 Linear + FP32-register epilogue activation (silu / gelu_tanh / gelu_exact).

    When output_hif4=True (for downstream HiF4 GEMM layers in inference / no-grad),
    returns (payload, meta, out_features) directly without writing BF16 to HBM.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "gelu",
        bias: bool = True,
        output_hif4: bool = False,
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.output_hif4 = output_hif4
        self.config = config or HiF4Config()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._rng_state = [0]
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor):
        if self.output_hif4:
            ext = get_ext()
            act_id = _EPILOGUE_ACT_MAP[self.activation]
            K = x.shape[-1]
            x_2d = x.reshape(-1, K).contiguous()
            stoch = (self.config.round_mode_fwd == "sr")
            a_pay, a_meta = ext.quantize_1d(x_2d, stoch, self.config.seed, self.config.nan_on_inf)
            b_pay, b_meta = ext.quantize_1d(self.weight, stoch, self.config.seed, self.config.nan_on_inf)
            _, c_pay, c_meta = ext.fused_gemm_act(
                a_pay, a_meta, b_pay, b_meta, self.bias, act_id, True,
                stoch, self.config.seed + 1, self.config.nan_on_inf, x.dtype
            )
            return c_pay.reshape(*x.shape[:-1], c_pay.shape[-2], 32), c_meta.reshape(*x.shape[:-1], c_meta.shape[-1]), self.out_features
        return _HiF4LinearActFn.apply(x, self.weight, self.bias, self.activation, self.config, self._rng_state)


class HiF4MLP(nn.Module):
    """End-to-end SwiGLU MLP using HiF4Linear (fc1) + holistic single-kernel HiF4SwiGLULinear (fc2)."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        bias: bool = False,
        config: Optional[HiF4Config] = None,
        device=None,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        self.linear_fc1 = HiF4Linear(
            hidden_size, 2 * ffn_hidden_size, bias=bias, config=config, device=device, dtype=dtype
        )
        self.linear_fc2 = HiF4SwiGLULinear(
            ffn_hidden_size, hidden_size, bias=bias, config=config, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor, is_first_microbatch: Optional[bool] = None) -> torch.Tensor:
        gate_up = self.linear_fc1(x, is_first_microbatch=is_first_microbatch)
        return self.linear_fc2(gate_up, is_first_microbatch=is_first_microbatch)
