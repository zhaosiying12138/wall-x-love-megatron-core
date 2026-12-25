"""SM120 HiFloat4 (HiF4) WallOssMcore patching & coarse-grained training recipe utilities.

Provides:
- HiF4RecipeConfig: coarse-grained recipe switches (linear_scope, attention, grad, RHT, SR, compound fusion).
- HiF4PatchedLayerNormLinear / HiF4PatchedRowLinear / HiF4PatchedLinear: drop-in replacements for
  Megatron-Core TELayerNormColumnParallelLinear, TERowParallelLinear, and nn.Linear that strictly
  preserve parameter names (`state_dict()` keys), `(out, bias)` return conventions, and
  `is_embedding_or_output_parameter` / `use_muon` parameter tags.
- HiF4DotProductAttention: per-document varlen THD HiF4 attention hook supporting MoT GQA (16 Q / 2 KV,
  head_dim=128, causal) and ViT MHA (16 Q / 16 KV, head_dim=80 padded to 128, bidirectional).
- patch_walloss_hif4(model, recipe_cfg): non-destructive in-place model patching.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hif4_ops import hif4_dequantize, hif4_matmul, hif4_quantize, reference as _hif4_ref
from hif4_ops._ext import get_ext as _get_hif4_ext
from hif4_ops.nn import (
    HiF4Config,
    _HiF4GELULinearFn,
    _HiF4LinearFn,
    _HiF4RMSNormLinearFn,
    _HiF4SwiGLULinearFn,
    _resolve_gemm_mode,
)


_RECIPE_PRESETS = {
    "all_mot_vit": dict(linear_scope="all_mot_vit", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "default": dict(linear_scope="all_mot_vit", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "all_linear": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "coarse_all_linear": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "grad_hif4": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "prefix_vit": dict(linear_scope="prefix_vit", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "coarse_prefix_vit": dict(linear_scope="prefix_vit", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "attn": dict(linear_scope="all_linear", quantize_attention=True, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "attn_hif4": dict(linear_scope="all_linear", quantize_attention=True, quantize_grad=True, rht_mode="none", sr_mode="none"),
    "grad_bf16": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=False, rht_mode="none", sr_mode="none"),
    "rht_wgrad": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="wgrad", sr_mode="none"),
    "rht_all": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="all", sr_mode="none"),
    "sr_grad": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="grad"),
    "sr_all": dict(linear_scope="all_linear", quantize_attention=False, quantize_grad=True, rht_mode="none", sr_mode="all"),
    "delayed_s10": dict(
        linear_scope="all_linear", quantize_attention=False, quantize_grad=True,
        rht_mode="none", sr_mode="none", delayed_interval=10, delayed_history_len=10, delayed_margin=1.0,
    ),
    "delayed_s4_m125": dict(
        linear_scope="all_linear", quantize_attention=False, quantize_grad=True,
        rht_mode="none", sr_mode="none", delayed_interval=4, delayed_history_len=4, delayed_margin=1.25,
    ),
    "hif4_all_attn_hif8": dict(
        linear_scope="all_linear", quantize_attention=False, quantize_grad=True,
        rht_mode="none", sr_mode="none", hif8_attention=True, hif8_action=False,
    ),
    "hif4_rht_all_attn_hif8": dict(
        linear_scope="all_linear", quantize_attention=False, quantize_grad=True,
        rht_mode="wgrad", sr_mode="none", hif8_attention=True, hif8_action=False,
    ),
    "hif4_prefix_vit_hif8_action": dict(
        linear_scope="prefix_vit", quantize_attention=False, quantize_grad=True,
        rht_mode="none", sr_mode="none", hif8_attention=False, hif8_action=True,
    ),
    "hif4_prefix_vit_hif8_action_attn": dict(
        linear_scope="prefix_vit", quantize_attention=False, quantize_grad=True,
        rht_mode="none", sr_mode="none", hif8_attention=True, hif8_action=True,
    ),
}


@dataclass
class HiF4RecipeConfig:
    """Coarse-grained HiFloat4 training recipe configuration."""

    linear_scope: str = "all_mot_vit"          # "all_mot_vit" | "all_linear" | "prefix_vit"
    quantize_attention: bool = False           # False | True
    attention_mode: str = "qkv_and_matmul"     # "qkv_and_matmul" | "qkv_only"
    quantize_grad: bool = True                 # True (dY/dX/dW in HiF4) | False (BF16 backward)
    rht_mode: str = "none"                     # "none" | "wgrad" | "all"
    sr_mode: str = "none"                      # "none" | "grad" | "all"
    use_fused_compound: bool = True            # RMSNorm+HiF4+GEMM, SwiGLU+HiF4+GEMM, GELU+HiF4+GEMM
    weight_2d: bool = False                    # False (CANN 1D default) | True (2D 64x64 quadtree)
    gemm_mode: str = "auto"                    # "auto" | "s4_karatsuba" | "bf16_tc"
    seed: int = 2026
    cache_weight: bool = True
    single_kernel_fusion: str = "auto"
    recompute_attn_if_needed: bool = True
    nan_on_inf: bool = False
    delayed_interval: int = 0                  # 0 = instantaneous block-64 E6M2; > 0 = delayed refresh cadence
    delayed_history_len: int = 10              # rolling amax history window length
    delayed_margin: float = 1.0                # safety multiplier on delayed amax
    hif8_attention: bool = False               # promote Attention (VitBlock + MoTLayer) to HiF8 SDPA
    hif8_action: bool = False                  # promote Action Expert (a_qkv, a_proj, a_mlp) to HiF8

    def __post_init__(self) -> None:
        if self.linear_scope not in ("all_mot_vit", "all_linear", "prefix_vit"):
            raise ValueError(f"Unsupported linear_scope={self.linear_scope!r}")
        if self.attention_mode not in ("qkv_and_matmul", "qkv_only"):
            raise ValueError(f"Unsupported attention_mode={self.attention_mode!r}")
        if self.rht_mode not in ("none", "wgrad", "all"):
            raise ValueError(f"Unsupported rht_mode={self.rht_mode!r}")
        if self.sr_mode not in ("none", "grad", "all"):
            raise ValueError(f"Unsupported sr_mode={self.sr_mode!r}")
        if self.delayed_interval < 0:
            raise ValueError(f"delayed_interval must be >= 0, got {self.delayed_interval}")
        if self.delayed_history_len < 1:
            raise ValueError(f"delayed_history_len must be >= 1, got {self.delayed_history_len}")
        if self.delayed_margin <= 0.0:
            raise ValueError(f"delayed_margin must be > 0, got {self.delayed_margin}")

    @classmethod
    def from_name(cls, name: str, **overrides) -> "HiF4RecipeConfig":
        if name not in _RECIPE_PRESETS:
            raise ValueError(f"Unknown HiF4 recipe preset {name!r}; expected one of {tuple(_RECIPE_PRESETS)}")
        kw = dict(_RECIPE_PRESETS[name])
        kw.update(overrides)
        return cls(**kw)

    def to_hif4_config(self) -> HiF4Config:
        return HiF4Config(
            round_mode_fwd="sr" if self.sr_mode == "all" else "rtn",
            round_mode_bwd="sr" if self.sr_mode in ("grad", "all") else "rtn",
            rht_fwd=(self.rht_mode == "all"),
            rht_dgrad=(self.rht_mode == "all"),
            rht_wgrad=(self.rht_mode in ("wgrad", "all")),
            weight_2d=bool(self.weight_2d),
            quantize_fwd=True,
            quantize_dgrad=bool(self.quantize_grad),
            quantize_wgrad=bool(self.quantize_grad),
            gemm_mode=self.gemm_mode,
            seed=int(self.seed),
            nan_on_inf=bool(self.nan_on_inf),
            cache_weight=bool(self.cache_weight),
            single_kernel_fusion=self.single_kernel_fusion,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def can_use_compound_fusion(self) -> bool:
        """Compound kernels (RMSNorm/SwiGLU/GELU + HiF4 + GEMM) do not currently support 2D weight, RHT, or delayed scaling."""
        return (
            bool(self.use_fused_compound)
            and (not self.weight_2d)
            and (self.rht_mode == "none")
            and (self.delayed_interval <= 0)
        )


def _rms_norm_diff(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight.to(x.dtype)


def _attach_bias(mod: nn.Module, orig: nn.Module) -> None:
    b = getattr(orig, "bias", None)
    if isinstance(b, nn.Parameter):
        mod.register_parameter("bias", b)
    elif isinstance(b, torch.Tensor) and b.numel() > 0:
        mod.register_buffer("bias", b)
    else:
        mod.register_parameter("bias", None)


_DELAYED_BIT_MASK_CACHE: dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_delayed_bit_masks(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _DELAYED_BIT_MASK_CACHE:
        l2 = (1 << torch.arange(8, dtype=torch.int32, device=device))
        l3 = (1 << torch.arange(16, dtype=torch.int32, device=device))
        _DELAYED_BIT_MASK_CACHE[device] = (l2, l3)
    return _DELAYED_BIT_MASK_CACHE[device]


@torch.no_grad()
def _quantize_hif4_delayed_gpu(
    x_2d: torch.Tensor,
    delayed_state: dict,
    role: str,
    *,
    interval: int,
    history_len: int,
    margin: float,
    update_state: bool,
    round_mode: str = "rtn",
    nan_on_inf: bool = False,
    chunk_rows: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded delayed-scaling HiF4 quantization on GPU with rolling tensor-amax history.

    Every `interval` calls (starting at call 0), updates the delayed E6M2 L1 scale:
        S_L1_delayed = ceil_E6M2(margin * max(history[-history_len:]) / 1.75)
    Between refreshes, holds S_L1_delayed constant while recording current amax into `history`.
    Uses row-chunked quantization with exact block-8 L2, block-4 L3, and S1P2 clamping at [-1.75, 1.75].
    """
    dev = x_2d.device
    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_blocks = (cols + 63) // 64
    if rows == 0 or num_blocks == 0:
        return (
            torch.empty((rows, num_blocks, 32), dtype=torch.uint8, device=dev),
            torch.empty((rows, num_blocks), dtype=torch.int32, device=dev),
        )

    e6m2_table, e6m2_thresh = _hif4_ref._get_e6m2_tables(dev)
    st = delayed_state.get(role)
    if st is None:
        st = {
            "history": torch.zeros(history_len, device=dev, dtype=torch.float32),
            "ptr": 0,
            "l1_code": None,
        }
        delayed_state[role] = st
    else:
        if st["history"].device != dev:
            st["history"] = st["history"].to(dev)
        if st["l1_code"] is not None and st["l1_code"].device != dev:
            st["l1_code"] = st["l1_code"].to(dev)

    # Pass 1: chunked amax (avoids allocating full-tensor FP32 temporary)
    cur_amax = torch.zeros((), device=dev, dtype=torch.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        chunk = x_2d[r0:r1].float()
        if nan_on_inf:
            mask = ~(torch.isnan(chunk) | torch.isinf(chunk))
            c_max = torch.where(mask, chunk.abs(), torch.zeros_like(chunk)).max()
        else:
            c_max = torch.where(torch.isnan(chunk), torch.zeros_like(chunk), chunk.abs()).max()
        cur_amax = torch.maximum(cur_amax, c_max)

    if update_state:
        idx = int(st["ptr"])
        if (idx % interval == 0) or (st["l1_code"] is None):
            amax_ref = (cur_amax if idx == 0 else st["history"].max()) * float(margin)
            l1_code = (
                torch.searchsorted(e6m2_thresh, amax_ref.reshape(1), right=False)
                .clamp(0, 254)
                .squeeze(0)
                .to(torch.int32)
            )
            st["l1_code"] = l1_code
        else:
            l1_code = st["l1_code"]
        st["history"][idx % history_len] = cur_amax
        st["ptr"] = idx + 1
    else:
        if st["l1_code"] is not None:
            l1_code = st["l1_code"]
        else:
            amax_ref = cur_amax * float(margin)
            l1_code = (
                torch.searchsorted(e6m2_thresh, amax_ref.reshape(1), right=False)
                .clamp(0, 254)
                .squeeze(0)
                .to(torch.int32)
            )

    cols_pad = num_blocks * 64
    s_l1 = e6m2_table[l1_code.to(torch.int64)]
    l2_mask, l3_mask = _get_delayed_bit_masks(dev)

    payload = torch.empty((rows, num_blocks, 32), dtype=torch.uint8, device=dev)
    meta = torch.empty((rows, num_blocks), dtype=torch.int32, device=dev)

    # Pass 2: chunked quantization directly into preallocated outputs (broadcasting L3 delta)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rc = r1 - r0
        chunk = x_2d[r0:r1].float()
        if cols_pad > cols:
            chunk = F.pad(chunk, (0, cols_pad - cols))
        xb = chunk.reshape(rc, num_blocks, 64)
        has_nan = torch.isnan(xb).any(dim=-1)
        if nan_on_inf:
            has_nan = has_nan | torch.isinf(xb).any(dim=-1)
        abs_x = torch.where(torch.isnan(xb), torch.zeros_like(xb), xb.abs())

        l1_blk = torch.where(has_nan, torch.full((rc, num_blocks), 255, device=dev, dtype=torch.int32), l1_code)

        amax_8 = abs_x.reshape(rc, num_blocks, 8, 8).amax(dim=-1)  # [rc, nb, 8]
        e2 = amax_8 <= (0.875 * s_l1)
        s2_8 = torch.where(e2, 0.5 * s_l1, s_l1)                    # [rc, nb, 8]
        s2_16 = s2_8.unsqueeze(-1).expand(rc, num_blocks, 8, 2).reshape(rc, num_blocks, 16)

        amax_4 = abs_x.reshape(rc, num_blocks, 16, 4).amax(dim=-1) # [rc, nb, 16]
        e3 = amax_4 <= (0.875 * s2_16)
        delta_16 = torch.where(e3, 0.5 * s2_16, s2_16).unsqueeze(-1)  # [rc, nb, 16, 1]

        a_val = torch.clamp(4.0 * (abs_x.reshape(rc, num_blocks, 16, 4) / delta_16), max=7.0).reshape(rc, num_blocks, 64)
        if round_mode == "sr":
            u = torch.rand_like(a_val)
            lo = torch.floor(a_val)
            mag = (lo + (u < (a_val - lo)).float()).to(torch.uint8).clamp(0, 7)
        else:
            mag = torch.round(a_val).to(torch.uint8)

        nibble = (((xb < 0) & (mag > 0)).to(torch.uint8) << 3) | mag
        nibble_pairs = nibble.reshape(rc, num_blocks, 32, 2)
        payload[r0:r1].copy_(nibble_pairs[..., 0] | (nibble_pairs[..., 1] << 4))

        l2_bits = (e2.to(torch.int32) * l2_mask).sum(dim=-1)
        l3_bits = (e3.to(torch.int32) * l3_mask).sum(dim=-1)
        meta[r0:r1].copy_((l1_blk & 0xFF) | ((l2_bits & 0xFF) << 8) | ((l3_bits & 0xFFFF) << 16))

    return payload, meta


class _HiF4DelayedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cfg: HiF4Config,
        delayed_state: dict,
        is_training: bool,
        delayed_interval: int,
        delayed_history_len: int,
        delayed_margin: float,
    ) -> torch.Tensor:
        ext = _get_hif4_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        out_dtype = x.dtype
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        if cfg.quantize_fwd:
            a_pay, a_meta = _quantize_hif4_delayed_gpu(
                x_2d,
                delayed_state,
                "x",
                interval=delayed_interval,
                history_len=delayed_history_len,
                margin=delayed_margin,
                update_state=is_training,
                round_mode=cfg.round_mode_fwd,
                nan_on_inf=cfg.nan_on_inf,
            )
            b_pay, b_meta = _quantize_hif4_delayed_gpu(
                weight,
                delayed_state,
                "w",
                interval=delayed_interval,
                history_len=delayed_history_len,
                margin=delayed_margin,
                update_state=is_training,
                round_mode=cfg.round_mode_fwd,
                nan_on_inf=cfg.nan_on_inf,
            )
            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, out_dtype, mode_id)
            del a_pay, a_meta, b_pay, b_meta
        else:
            y_2d = F.linear(x_2d, weight.to(out_dtype), bias.to(out_dtype) if bias is not None else None)

        ctx.save_for_backward(x, weight, bias)
        ctx.cfg = cfg
        ctx.delayed_state = delayed_state
        ctx.is_training = is_training
        ctx.delayed_interval = delayed_interval
        ctx.delayed_history_len = delayed_history_len
        ctx.delayed_margin = delayed_margin
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        delayed_state: dict = ctx.delayed_state
        is_training: bool = ctx.is_training
        interval: int = ctx.delayed_interval
        history_len: int = ctx.delayed_history_len
        margin: float = ctx.delayed_margin
        ext = _get_hif4_ext()

        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        dx = dw = db = None
        dy_updated = False

        if ctx.needs_input_grad[0]:
            if cfg.quantize_dgrad:
                dy_pay, dy_meta = _quantize_hif4_delayed_gpu(
                    dy_2d,
                    delayed_state,
                    "dy",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=is_training,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                dy_updated = True
                w_t = weight.t().contiguous()
                wt_pay, wt_meta = _quantize_hif4_delayed_gpu(
                    w_t,
                    delayed_state,
                    "w",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=False,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                del w_t
                dx_2d = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, x.dtype, mode_id)
                del dy_pay, dy_meta, wt_pay, wt_meta
            else:
                dx_2d = torch.matmul(dy_2d.to(x.dtype), weight.to(x.dtype))
            dx = dx_2d.reshape(ctx.orig_shape)
            del dx_2d

        if ctx.needs_input_grad[1]:
            if cfg.quantize_wgrad:
                dy_t = dy_2d.t().contiguous()
                dyt_pay, dyt_meta = _quantize_hif4_delayed_gpu(
                    dy_t,
                    delayed_state,
                    "dy",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=(is_training and not dy_updated),
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                del dy_t
                x_t = x_2d.t().contiguous()
                xt_pay, xt_meta = _quantize_hif4_delayed_gpu(
                    x_t,
                    delayed_state,
                    "x",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=False,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                del x_t
                dw = ext.gemm(dyt_pay, dyt_meta, xt_pay, xt_meta, None, weight.dtype, mode_id)
                del dyt_pay, dyt_meta, xt_pay, xt_meta
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), x_2d.to(weight.dtype))

        if bias is not None and ctx.needs_input_grad[2]:
            db = dy_2d.sum(dim=0).to(bias.dtype)

        return dx, dw, db, None, None, None, None, None, None


class _HiF4DelayedRMSNormLinearFn(torch.autograd.Function):
    """Memory-lean RMSNorm + Delayed-Scaling HiF4 GEMM (saves only x, norm_weight, inv_rms, weight, bias)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        cfg: HiF4Config,
        delayed_state: dict,
        is_training: bool,
        delayed_interval: int,
        delayed_history_len: int,
        delayed_margin: float,
    ) -> torch.Tensor:
        ext = _get_hif4_ext()
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        with torch.no_grad():
            xf = x_2d.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1) + float(eps))
            norm_x_2d = (xf * inv_rms.unsqueeze(-1) * norm_weight.float()).to(x.dtype)
            del xf

        if cfg.quantize_fwd:
            a_pay, a_meta = _quantize_hif4_delayed_gpu(
                norm_x_2d,
                delayed_state,
                "x",
                interval=delayed_interval,
                history_len=delayed_history_len,
                margin=delayed_margin,
                update_state=is_training,
                round_mode=cfg.round_mode_fwd,
                nan_on_inf=cfg.nan_on_inf,
            )
            del norm_x_2d
            b_pay, b_meta = _quantize_hif4_delayed_gpu(
                weight,
                delayed_state,
                "w",
                interval=delayed_interval,
                history_len=delayed_history_len,
                margin=delayed_margin,
                update_state=is_training,
                round_mode=cfg.round_mode_fwd,
                nan_on_inf=cfg.nan_on_inf,
            )
            y_2d = ext.gemm(a_pay, a_meta, b_pay, b_meta, bias, x.dtype, mode_id)
            del a_pay, a_meta, b_pay, b_meta
        else:
            y_2d = F.linear(norm_x_2d, weight.to(x.dtype), bias.to(x.dtype) if bias is not None else None)
            del norm_x_2d

        ctx.save_for_backward(x, norm_weight, inv_rms, weight, bias)
        ctx.cfg = cfg
        ctx.delayed_state = delayed_state
        ctx.is_training = is_training
        ctx.delayed_interval = delayed_interval
        ctx.delayed_history_len = delayed_history_len
        ctx.delayed_margin = delayed_margin
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, norm_weight, inv_rms, weight, bias = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        delayed_state: dict = ctx.delayed_state
        is_training: bool = ctx.is_training
        interval: int = ctx.delayed_interval
        history_len: int = ctx.delayed_history_len
        margin: float = ctx.delayed_margin
        ext = _get_hif4_ext()

        N, K = weight.shape
        x_2d = x.reshape(-1, K).contiguous()
        dy_2d = grad_out.reshape(-1, N).contiguous()
        mode_id = _resolve_gemm_mode(cfg.gemm_mode)

        dx = d_nw = dw = db = None
        dy_updated = False

        if ctx.needs_input_grad[2]:
            norm_x_2d = (x_2d.to(torch.float32) * inv_rms.unsqueeze(-1) * norm_weight.to(torch.float32)).to(x.dtype)
            if cfg.quantize_wgrad:
                dy_t = dy_2d.t().contiguous()
                dyt_pay, dyt_meta = _quantize_hif4_delayed_gpu(
                    dy_t,
                    delayed_state,
                    "dy",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=is_training,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                dy_updated = True
                del dy_t
                nx_t = norm_x_2d.t().contiguous()
                del norm_x_2d
                xt_pay, xt_meta = _quantize_hif4_delayed_gpu(
                    nx_t,
                    delayed_state,
                    "x",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=False,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                del nx_t
                dw = ext.gemm(dyt_pay, dyt_meta, xt_pay, xt_meta, None, weight.dtype, mode_id)
                del dyt_pay, dyt_meta, xt_pay, xt_meta
            else:
                dw = torch.matmul(dy_2d.t().to(weight.dtype), norm_x_2d.to(weight.dtype))
                del norm_x_2d

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            if cfg.quantize_dgrad:
                dy_pay, dy_meta = _quantize_hif4_delayed_gpu(
                    dy_2d,
                    delayed_state,
                    "dy",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=(is_training and not dy_updated),
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                w_t = weight.t().contiguous()
                wt_pay, wt_meta = _quantize_hif4_delayed_gpu(
                    w_t,
                    delayed_state,
                    "w",
                    interval=interval,
                    history_len=history_len,
                    margin=margin,
                    update_state=False,
                    round_mode=cfg.round_mode_bwd,
                    nan_on_inf=cfg.nan_on_inf,
                )
                del w_t
                d_norm_x = ext.gemm(dy_pay, dy_meta, wt_pay, wt_meta, None, x.dtype, mode_id)
                del dy_pay, dy_meta, wt_pay, wt_meta
            else:
                d_norm_x = torch.matmul(dy_2d.to(x.dtype), weight.to(x.dtype))
            dx_2d, d_norm_w = ext.rmsnorm_bwd(d_norm_x, x_2d, norm_weight, inv_rms)
            del d_norm_x
            dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
            d_nw = d_norm_w if ctx.needs_input_grad[1] else None

        if bias is not None and ctx.needs_input_grad[3]:
            db = dy_2d.sum(dim=0).to(bias.dtype)

        return dx, d_nw, dw, db, None, None, None, None, None, None, None


# -----------------------------------------------------------------------------
# Patched Linear Modules (preserving exact parameter names, tags & return types)
# -----------------------------------------------------------------------------
class HiF4PatchedLayerNormLinear(nn.Module):
    """Drop-in replacement for Megatron-Core `TELayerNormColumnParallelLinear`."""

    def __init__(
        self,
        orig: nn.Module,
        hif4_cfg: HiF4Config,
        *,
        use_compound: bool = True,
        eps: float = 1e-6,
        delayed_interval: int = 0,
        delayed_history_len: int = 10,
        delayed_margin: float = 1.0,
    ) -> None:
        super().__init__()
        if not hasattr(orig, "layer_norm_weight"):
            raise AttributeError(f"Expected layer_norm_weight on {type(orig).__name__}")
        self.register_parameter("layer_norm_weight", orig.layer_norm_weight)
        self.register_parameter("weight", orig.weight)
        _attach_bias(self, orig)

        self.in_features = int(orig.weight.shape[1])
        self.out_features = int(orig.weight.shape[0])
        self.eps = float(getattr(orig, "eps", eps))
        self.te_return_bias = bool(getattr(orig, "te_return_bias", False))
        self.tp_size = int(getattr(orig, "tp_size", 1))
        self.hif4_cfg = hif4_cfg
        self.use_compound = bool(use_compound)
        self.delayed_interval = int(delayed_interval)
        self.delayed_history_len = int(delayed_history_len)
        self.delayed_margin = float(delayed_margin)
        self.is_first_microbatch: Optional[bool] = True
        self._rng_state = [0]
        self._weight_cache: dict = {}
        self._delayed_state: dict = {}

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.tp_size > 1:
            from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region
            x = copy_to_tensor_model_parallel_region(x)

        if x.dtype != self.layer_norm_weight.dtype:
            x = x.to(self.layer_norm_weight.dtype)

        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias) else self.bias

        if self.delayed_interval > 0:
            out = _HiF4DelayedRMSNormLinearFn.apply(
                x,
                self.layer_norm_weight,
                self.weight,
                bias_fwd,
                self.eps,
                self.hif4_cfg,
                self._delayed_state,
                self.training,
                self.delayed_interval,
                self.delayed_history_len,
                self.delayed_margin,
            )
        elif (
            self.use_compound
            and self.hif4_cfg.quantize_fwd
            and not self.hif4_cfg.weight_2d
            and not (self.hif4_cfg.rht_fwd or self.hif4_cfg.rht_dgrad or self.hif4_cfg.rht_wgrad)
        ):
            out = _HiF4RMSNormLinearFn.apply(
                x, self.layer_norm_weight, self.weight, bias_fwd, self.eps, self.hif4_cfg, self._rng_state
            )
        else:
            norm_x = _rms_norm_diff(x, self.layer_norm_weight, eps=self.eps)
            out = _HiF4LinearFn.apply(
                norm_x,
                self.weight,
                bias_fwd,
                self.hif4_cfg,
                self._rng_state,
                self._weight_cache,
                self.is_first_microbatch,
            )

        self.is_first_microbatch = False
        if self.te_return_bias and has_bias:
            return out, self.bias
        return out, None


class HiF4PatchedRowLinear(nn.Module):
    """Drop-in replacement for Megatron-Core `TERowParallelLinear`."""

    def __init__(
        self,
        orig: nn.Module,
        hif4_cfg: HiF4Config,
        *,
        use_compound: bool = True,
        delayed_interval: int = 0,
        delayed_history_len: int = 10,
        delayed_margin: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_parameter("weight", orig.weight)
        _attach_bias(self, orig)

        self.in_features = int(orig.weight.shape[1])
        self.out_features = int(orig.weight.shape[0])
        self.te_return_bias = bool(getattr(orig, "te_return_bias", False))
        self.tp_size = int(getattr(orig, "tp_size", 1))
        self.hif4_cfg = hif4_cfg
        self.use_compound = bool(use_compound)
        self.delayed_interval = int(delayed_interval)
        self.delayed_history_len = int(delayed_history_len)
        self.delayed_margin = float(delayed_margin)
        self.is_first_microbatch: Optional[bool] = True
        self._rng_state = [0]
        self._weight_cache: dict = {}
        self._delayed_state: dict = {}

    def _finish(self, out: torch.Tensor, has_bias: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.tp_size > 1:
            from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
            out = reduce_from_tensor_model_parallel_region(out)
            if has_bias and not self.te_return_bias:
                out = out + self.bias.to(out.dtype)
        self.is_first_microbatch = False
        if self.te_return_bias and has_bias:
            return out, self.bias
        return out, None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias or self.tp_size > 1) else self.bias
        if self.delayed_interval > 0:
            out = _HiF4DelayedLinearFn.apply(
                x,
                self.weight,
                bias_fwd,
                self.hif4_cfg,
                self._delayed_state,
                self.training,
                self.delayed_interval,
                self.delayed_history_len,
                self.delayed_margin,
            )
        else:
            out = _HiF4LinearFn.apply(
                x,
                self.weight,
                bias_fwd,
                self.hif4_cfg,
                self._rng_state,
                self._weight_cache,
                self.is_first_microbatch,
            )
        return self._finish(out, has_bias)

    def forward_swiglu(self, gate_up: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias or self.tp_size > 1) else self.bias
        if (
            self.use_compound
            and self.hif4_cfg.quantize_fwd
            and not self.hif4_cfg.weight_2d
            and not (self.hif4_cfg.rht_fwd or self.hif4_cfg.rht_dgrad or self.hif4_cfg.rht_wgrad)
        ):
            out = _HiF4SwiGLULinearFn.apply(
                gate_up,
                self.weight,
                bias_fwd,
                self.hif4_cfg,
                self._rng_state,
                self._weight_cache,
                self.is_first_microbatch,
            )
            return self._finish(out, has_bias)
        g, u = gate_up.chunk(2, dim=-1)
        act = (F.silu(g.float()) * u.float()).to(gate_up.dtype)
        return self.forward(act)


class HiF4PatchedLinear(nn.Module):
    """Drop-in replacement for `torch.nn.Linear` (e.g. `VisionTower.merger_fc1/fc2`)."""

    def __init__(
        self,
        orig: nn.Linear,
        hif4_cfg: HiF4Config,
        *,
        use_compound: bool = True,
        delayed_interval: int = 0,
        delayed_history_len: int = 10,
        delayed_margin: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_parameter("weight", orig.weight)
        _attach_bias(self, orig)
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.hif4_cfg = hif4_cfg
        self.use_compound = bool(use_compound)
        self.delayed_interval = int(delayed_interval)
        self.delayed_history_len = int(delayed_history_len)
        self.delayed_margin = float(delayed_margin)
        self.is_first_microbatch: Optional[bool] = True
        self._rng_state = [0]
        self._weight_cache: dict = {}
        self._delayed_state: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.delayed_interval > 0:
            out = _HiF4DelayedLinearFn.apply(
                x,
                self.weight,
                self.bias,
                self.hif4_cfg,
                self._delayed_state,
                self.training,
                self.delayed_interval,
                self.delayed_history_len,
                self.delayed_margin,
            )
        else:
            out = _HiF4LinearFn.apply(
                x,
                self.weight,
                self.bias,
                self.hif4_cfg,
                self._rng_state,
                self._weight_cache,
                self.is_first_microbatch,
            )
        self.is_first_microbatch = False
        return out

    def forward_gelu(self, x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
        if (
            self.use_compound
            and self.hif4_cfg.quantize_fwd
            and not self.hif4_cfg.weight_2d
            and not (self.hif4_cfg.rht_fwd or self.hif4_cfg.rht_dgrad or self.hif4_cfg.rht_wgrad)
        ):
            out = _HiF4GELULinearFn.apply(
                x,
                self.weight,
                self.bias,
                approximate,
                self.hif4_cfg,
                self._rng_state,
                self._weight_cache,
                self.is_first_microbatch,
            )
            self.is_first_microbatch = False
            return out
        return self.forward(F.gelu(x, approximate=approximate))


# -----------------------------------------------------------------------------
# HiFloat4 Attention Autograd Primitives & Varlen THD Wrapper
# -----------------------------------------------------------------------------
class _HiF4QuantSTE(torch.autograd.Function):
    """Quantize-dequantize Q/K/V via HiF4 in forward, optional HiF4 grad quantization in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cfg: HiF4Config) -> torch.Tensor:
        pay, meta, cols = hif4_quantize(x, round_mode=cfg.round_mode_fwd, seed=cfg.seed, nan_on_inf=cfg.nan_on_inf)
        ctx.cfg = cfg
        return hif4_dequantize(pay, meta, cols=cols, dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cfg: HiF4Config = ctx.cfg
        if cfg.quantize_dgrad:
            pay, meta, cols = hif4_quantize(grad_out, round_mode=cfg.round_mode_bwd, seed=cfg.seed + 11, nan_on_inf=cfg.nan_on_inf)
            return hif4_dequantize(pay, meta, cols=cols, dtype=grad_out.dtype), None
        return grad_out, None


class _HiF4BatchedMatmulFn(torch.autograd.Function):
    """Autograd-enabled batched HiF4 matmul C = A @ B^T (if transpose_b) else A @ B."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, transpose_b: bool, cfg: HiF4Config) -> torch.Tensor:
        out = hif4_matmul(
            a,
            b,
            transpose_b=transpose_b,
            round_mode_a=cfg.round_mode_fwd,
            round_mode_b=cfg.round_mode_fwd,
            seed=cfg.seed,
            rht=cfg.rht_fwd,
            gemm_mode=cfg.gemm_mode,
            out_dtype=a.dtype,
        )
        ctx.save_for_backward(a, b)
        ctx.transpose_b = transpose_b
        ctx.cfg = cfg
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        cfg: HiF4Config = ctx.cfg
        da = db = None

        if ctx.transpose_b:
            # C = A @ B^T  =>  dA = dC @ B,  dB = dC^T @ A
            if ctx.needs_input_grad[0]:
                if cfg.quantize_dgrad:
                    da = hif4_matmul(
                        grad_out, b, transpose_b=False,
                        round_mode_a=cfg.round_mode_bwd, round_mode_b=cfg.round_mode_bwd,
                        seed=cfg.seed + 17, rht=cfg.rht_dgrad, gemm_mode=cfg.gemm_mode, out_dtype=a.dtype,
                    )
                else:
                    da = torch.matmul(grad_out.to(a.dtype), b.to(a.dtype))
            if ctx.needs_input_grad[1]:
                if cfg.quantize_dgrad:
                    db = hif4_matmul(
                        grad_out.transpose(-2, -1).contiguous(), a, transpose_b=False,
                        round_mode_a=cfg.round_mode_bwd, round_mode_b=cfg.round_mode_bwd,
                        seed=cfg.seed + 31, rht=cfg.rht_dgrad, gemm_mode=cfg.gemm_mode, out_dtype=b.dtype,
                    )
                else:
                    db = torch.matmul(grad_out.transpose(-2, -1).to(b.dtype), a.to(b.dtype))
        else:
            # C = A @ B  =>  dA = dC @ B^T,  dB = A^T @ dC
            if ctx.needs_input_grad[0]:
                if cfg.quantize_dgrad:
                    da = hif4_matmul(
                        grad_out, b, transpose_b=True,
                        round_mode_a=cfg.round_mode_bwd, round_mode_b=cfg.round_mode_bwd,
                        seed=cfg.seed + 17, rht=cfg.rht_dgrad, gemm_mode=cfg.gemm_mode, out_dtype=a.dtype,
                    )
                else:
                    da = torch.matmul(grad_out.to(a.dtype), b.transpose(-2, -1).to(a.dtype))
            if ctx.needs_input_grad[1]:
                if cfg.quantize_dgrad:
                    db = hif4_matmul(
                        a.transpose(-2, -1).contiguous(), grad_out, transpose_b=False,
                        round_mode_a=cfg.round_mode_bwd, round_mode_b=cfg.round_mode_bwd,
                        seed=cfg.seed + 31, rht=cfg.rht_dgrad, gemm_mode=cfg.gemm_mode, out_dtype=b.dtype,
                    )
                else:
                    db = torch.matmul(a.transpose(-2, -1).to(b.dtype), grad_out.to(b.dtype))

        return da, db, None, None


class HiF4DotProductAttention(nn.Module):
    """HiF4-capable wrapper around Megatron-Core `TEDotProductAttention` for `thd` packed sequences.

    Handles both:
    - MoT GQA: `16` Q heads, `2` KV heads, `head_dim=128`, `AttnMaskType.padding_causal`
    - ViT MHA: `16` Q heads, `16` KV heads, `head_dim=80` (automatically padded to 128 in `hif4_matmul`),
      `AttnMaskType.padding`
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        hif4_cfg: HiF4Config,
        *,
        attention_mode: str = "qkv_and_matmul",
        max_chunk_score_elems: int = 12_000_000,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.hif4_cfg = hif4_cfg
        self.attention_mode = attention_mode
        self.max_chunk_score_elems = int(max_chunk_score_elems)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        attn_mask_type: Any,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[Any] = None,
        num_splits: Optional[int] = None,
        bf16_backward: Optional[bool] = None,
    ) -> torch.Tensor:
        if self.attention_mode == "qkv_only" or packed_seq_params is None:
            q_q = _HiF4QuantSTE.apply(query, self.hif4_cfg)
            k_q = _HiF4QuantSTE.apply(key, self.hif4_cfg)
            v_q = _HiF4QuantSTE.apply(value, self.hif4_cfg)
            return self.orig_attn(
                q_q,
                k_q,
                v_q,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                num_splits=num_splits,
                bf16_backward=bf16_backward,
            )

        # qkv_and_matmul: per-document varlen attention using HiF4 batched matmul for QK^T and PV
        # Match TEDotProductAttention's CUDA RNG offset increment (+16) so CRN noise stays aligned
        if query.is_cuda and not torch.cuda.is_current_stream_capturing():
            dev_idx = query.device.index or 0
            g_rng = torch.cuda.default_generators[dev_idx]
            g_rng.set_offset(g_rng.get_offset() + 16)

        # query: [T, H_q, D], key: [T, H_kv, D], value: [T, H_kv, D]
        T, h_q, hd = query.shape
        h_kv = key.shape[1]
        if h_kv != h_q:
            hpg = h_q // h_kv
            key = key.repeat_interleave(hpg, dim=1)
            value = value.repeat_interleave(hpg, dim=1)

        cu = packed_seq_params.cu_seqlens_q.to(torch.int64).tolist()
        is_causal = "causal" in str(attn_mask_type).lower()
        scale = 1.0 / math.sqrt(float(hd))

        # Collect non-empty documents (start, end, length)
        docs = [(cu[i], cu[i + 1], cu[i + 1] - cu[i]) for i in range(len(cu) - 1) if cu[i + 1] > cu[i]]
        if not docs:
            return query.new_zeros((T, h_q * hd))

        out_buf = query.new_zeros((T, h_q * hd))

        # Group docs into memory-bounded chunks so ViT windows run in 1 batched call while images chunk safely
        idx = 0
        n_docs = len(docs)
        while idx < n_docs:
            max_l = docs[idx][2]
            end_idx = idx + 1
            while end_idx < n_docs:
                cand_max_l = max(max_l, docs[end_idx][2])
                cand_cnt = end_idx - idx + 1
                if cand_cnt * h_q * cand_max_l * cand_max_l > self.max_chunk_score_elems:
                    break
                max_l = cand_max_l
                end_idx += 1

            chunk_docs = docs[idx:end_idx]
            c_len = len(chunk_docs)
            idx = end_idx

            if c_len == 1 and chunk_docs[0][2] == max_l:
                s0, e0, l0 = chunk_docs[0]
                qd = query[s0:e0].transpose(0, 1).contiguous()   # [H_q, L, D]
                kd = key[s0:e0].transpose(0, 1).contiguous()
                vd = value[s0:e0].transpose(0, 1).contiguous()
                scores = _HiF4BatchedMatmulFn.apply(qd, kd, True, self.hif4_cfg).float() * scale
                if is_causal:
                    causal_mask = torch.triu(
                        torch.ones((l0, l0), device=query.device, dtype=torch.bool), diagonal=1
                    )
                    scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1).to(query.dtype)
                od = _HiF4BatchedMatmulFn.apply(probs, vd, False, self.hif4_cfg)  # [H_q, L, D]
                out_buf[s0:e0] = od.transpose(0, 1).reshape(l0, h_q * hd)
            else:
                q_pad = query.new_zeros((c_len, h_q, max_l, hd))
                k_pad = query.new_zeros((c_len, h_q, max_l, hd))
                v_pad = query.new_zeros((c_len, h_q, max_l, hd))
                lens_t = torch.tensor([d[2] for d in chunk_docs], device=query.device, dtype=torch.int64)

                for b_i, (s_d, e_d, l_d) in enumerate(chunk_docs):
                    q_pad[b_i, :, :l_d, :] = query[s_d:e_d].transpose(0, 1)
                    k_pad[b_i, :, :l_d, :] = key[s_d:e_d].transpose(0, 1)
                    v_pad[b_i, :, :l_d, :] = value[s_d:e_d].transpose(0, 1)

                q_flat = q_pad.reshape(c_len * h_q, max_l, hd)
                k_flat = k_pad.reshape(c_len * h_q, max_l, hd)
                v_flat = v_pad.reshape(c_len * h_q, max_l, hd)

                scores = _HiF4BatchedMatmulFn.apply(q_flat, k_flat, True, self.hif4_cfg).float() * scale
                scores = scores.view(c_len, h_q, max_l, max_l)

                pos = torch.arange(max_l, device=query.device, dtype=torch.int64)
                valid_q = pos.unsqueeze(0) < lens_t.unsqueeze(1)  # [c_len, max_l]
                valid_k = pos.unsqueeze(0) < lens_t.unsqueeze(1)  # [c_len, max_l]
                # Keep at least j < L_d unmasked even for padding query rows so softmax never emits NaN
                valid_mask = valid_k.unsqueeze(1).expand(c_len, max_l, max_l)
                if is_causal:
                    q_pos = torch.minimum(pos.unsqueeze(0), (lens_t - 1).unsqueeze(1))  # [c_len, max_l]
                    causal_ok = pos.view(1, 1, max_l) <= q_pos.unsqueeze(-1)
                    valid_mask = valid_mask & causal_ok

                scores = scores.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
                probs = F.softmax(scores, dim=-1) * valid_q.view(c_len, 1, max_l, 1).to(torch.float32)
                probs = probs.to(query.dtype).reshape(c_len * h_q, max_l, max_l)

                od = _HiF4BatchedMatmulFn.apply(probs, v_flat, False, self.hif4_cfg)
                od = od.view(c_len, h_q, max_l, hd)
                for b_i, (s_d, e_d, l_d) in enumerate(chunk_docs):
                    out_buf[s_d:e_d] = od[b_i, :, :l_d, :].transpose(0, 1).reshape(l_d, h_q * hd)

        return out_buf


# -----------------------------------------------------------------------------
# Model Patcher for WallOssMcore
# -----------------------------------------------------------------------------
def _patch_mlp_swiglu(
    mlp: nn.Module,
    hif4_cfg: HiF4Config,
    use_compound: bool,
    *,
    delayed_interval: int = 0,
    delayed_history_len: int = 10,
    delayed_margin: float = 1.0,
) -> None:
    """Replace mlp.linear_fc1 / linear_fc2 and wire holistic SwiGLU+HiF4+GEMM when eligible."""
    mlp.linear_fc1 = HiF4PatchedLayerNormLinear(
        mlp.linear_fc1,
        hif4_cfg,
        use_compound=use_compound,
        eps=1e-6,
        delayed_interval=delayed_interval,
        delayed_history_len=delayed_history_len,
        delayed_margin=delayed_margin,
    )
    mlp.linear_fc2 = HiF4PatchedRowLinear(
        mlp.linear_fc2,
        hif4_cfg,
        use_compound=use_compound,
        delayed_interval=delayed_interval,
        delayed_history_len=delayed_history_len,
        delayed_margin=delayed_margin,
    )

    if use_compound:
        def _hif4_mlp_forward(hidden_states: torch.Tensor, per_token_scale: Optional[torch.Tensor] = None, **kwargs):
            gate_up, bias_parallel = mlp.linear_fc1(hidden_states)
            if bias_parallel is not None:
                gate_up = gate_up + bias_parallel
            if per_token_scale is not None:
                g, u = gate_up.chunk(2, dim=-1)
                act = (F.silu(g.float()) * u.float()) * per_token_scale.unsqueeze(-1).float()
                return mlp.linear_fc2(act.to(hidden_states.dtype))
            # If forward hooks are attached to linear_fc2 (e.g. activation probe), invoke linear_fc2(act)
            if mlp.linear_fc2._forward_hooks:
                g, u = gate_up.chunk(2, dim=-1)
                act = (F.silu(g.float()) * u.float()).to(hidden_states.dtype)
                return mlp.linear_fc2(act)
            return mlp.linear_fc2.forward_swiglu(gate_up)

        mlp.forward = _hif4_mlp_forward


def patch_walloss_hif4(model: nn.Module, recipe_cfg: Optional[HiF4RecipeConfig] = None) -> Dict[str, Any]:
    """Patch `WallOssMcore` in-place with SM120 HiFloat4 operators.

    Strictly preserves `state_dict()` parameter names, `(out, bias)` return conventions, and
    `is_embedding_or_output_parameter` / `use_muon` tags.
    """
    cfg = recipe_cfg or HiF4RecipeConfig()
    if cfg.hif8_attention or cfg.hif8_action:
        from hif4.hif8_hybrid import apply_hif4_hif8_hybrid

        if cfg.hif8_action and cfg.hif8_attention:
            hybrid_mode = "hif4_prefix_vit_hif8_action_attn"
        elif cfg.hif8_action:
            hybrid_mode = "hif4_prefix_vit_hif8_action"
        elif cfg.rht_mode != "none":
            hybrid_mode = "hif4_rht_all_attn_hif8"
        else:
            hybrid_mode = "hif4_all_attn_hif8"

        h_info = apply_hif4_hif8_hybrid(
            model,
            hybrid_mode,
            recompute_attn=cfg.recompute_attn_if_needed,
            rht_mode=cfg.rht_mode,
        )
        all_linears = list(h_info["hif4_linears"]) + list(h_info["hif8_linears"])
        all_attns = list(h_info["hif8_attns"])
        info = {
            "recipe": cfg.to_dict(),
            "use_compound_fusion": cfg.can_use_compound_fusion(),
            "quantized_linears_count": len(all_linears),
            "quantized_attns_count": len(all_attns),
            "quantized_linears": all_linears,
            "quantized_attns": all_attns,
            "hybrid_info": h_info,
        }
        model._hif4_patch_info = info
        return info

    hif4_cfg = cfg.to_hif4_config()
    use_compound = cfg.can_use_compound_fusion()
    d_kw = dict(
        delayed_interval=cfg.delayed_interval,
        delayed_history_len=cfg.delayed_history_len,
        delayed_margin=cfg.delayed_margin,
    )

    patched_linears: List[str] = []
    patched_attns: List[str] = []

    # 1) VisionTower blocks (always included in all scopes: prefix_vit, all_mot_vit, all_linear)
    for b_idx, blk in enumerate(model.visual.blocks):
        blk.qkv = HiF4PatchedLayerNormLinear(blk.qkv, hif4_cfg, use_compound=use_compound, eps=1e-6, **d_kw)
        blk.proj = HiF4PatchedRowLinear(blk.proj, hif4_cfg, use_compound=use_compound, **d_kw)
        _patch_mlp_swiglu(blk.mlp, hif4_cfg, use_compound=use_compound, **d_kw)
        patched_linears.extend([
            f"visual.blocks.{b_idx}.qkv",
            f"visual.blocks.{b_idx}.proj",
            f"visual.blocks.{b_idx}.mlp.linear_fc1",
            f"visual.blocks.{b_idx}.mlp.linear_fc2",
        ])
        if cfg.quantize_attention:
            blk.attn = HiF4DotProductAttention(
                blk.attn, hif4_cfg, attention_mode=cfg.attention_mode
            )
            if cfg.recompute_attn_if_needed:
                blk.checkpoint_attn = True
            patched_attns.append(f"visual.blocks.{b_idx}.attn")

    # 2) VisionTower merger (included in all_linear scope)
    if cfg.linear_scope == "all_linear":
        model.visual.merger_fc1 = HiF4PatchedLinear(model.visual.merger_fc1, hif4_cfg, use_compound=use_compound, **d_kw)
        model.visual.merger_fc2 = HiF4PatchedLinear(model.visual.merger_fc2, hif4_cfg, use_compound=use_compound, **d_kw)
        patched_linears.extend(["visual.merger_fc1", "visual.merger_fc2"])

        if use_compound:
            vis = model.visual

            def _hif4_visual_forward(patches, vit_pos, win_idx, win_inv, psp_win, psp_img):
                hidden = vis.patch_w.shape[0]
                x = F.linear(patches.to(vis.patch_w.dtype), vis.patch_w.view(hidden, -1))
                x = x.view(-1, vis.merge, x.shape[-1])[win_idx].reshape(-1, x.shape[-1]).unsqueeze(1)
                emb = vis.rope(vit_pos[1:])
                for i, blk in enumerate(vis.blocks):
                    x = blk(x, emb, psp_img if i in vis.fullatt else psp_win)
                x = vis.ln_q(x).reshape(-1, vis.merge * x.shape[-1])
                h1 = vis.merger_fc1(x)
                if vis.merger_fc2._forward_hooks:
                    x = vis.merger_fc2(F.gelu(h1))
                else:
                    x = vis.merger_fc2.forward_gelu(h1, approximate="none")
                return x[win_inv]

            vis.forward = _hif4_visual_forward

    # 3) MoT LM layers
    include_action = cfg.linear_scope in ("all_mot_vit", "all_linear")
    for l_idx, lyr in enumerate(model.layers):
        lyr.p_qkv = HiF4PatchedLayerNormLinear(lyr.p_qkv, hif4_cfg, use_compound=use_compound, eps=1e-6, **d_kw)
        lyr.p_proj = HiF4PatchedRowLinear(lyr.p_proj, hif4_cfg, use_compound=use_compound, **d_kw)
        _patch_mlp_swiglu(lyr.p_mlp, hif4_cfg, use_compound=use_compound, **d_kw)
        patched_linears.extend([
            f"layers.{l_idx}.p_qkv",
            f"layers.{l_idx}.p_proj",
            f"layers.{l_idx}.p_mlp.linear_fc1",
            f"layers.{l_idx}.p_mlp.linear_fc2",
        ])

        if include_action:
            lyr.a_qkv = HiF4PatchedLayerNormLinear(lyr.a_qkv, hif4_cfg, use_compound=use_compound, eps=1e-6, **d_kw)
            lyr.a_proj = HiF4PatchedRowLinear(lyr.a_proj, hif4_cfg, use_compound=use_compound, **d_kw)
            _patch_mlp_swiglu(lyr.a_mlp, hif4_cfg, use_compound=use_compound, **d_kw)
            patched_linears.extend([
                f"layers.{l_idx}.a_qkv",
                f"layers.{l_idx}.a_proj",
                f"layers.{l_idx}.a_mlp.linear_fc1",
                f"layers.{l_idx}.a_mlp.linear_fc2",
            ])

        if cfg.quantize_attention:
            lyr.attn = HiF4DotProductAttention(
                lyr.attn, hif4_cfg, attention_mode=cfg.attention_mode
            )
            if cfg.recompute_attn_if_needed:
                lyr.checkpoint_attn = True
            patched_attns.append(f"layers.{l_idx}.attn")

    info = {
        "recipe": cfg.to_dict(),
        "use_compound_fusion": use_compound,
        "quantized_linears_count": len(patched_linears),
        "quantized_attns_count": len(patched_attns),
        "quantized_linears": patched_linears,
        "quantized_attns": patched_attns,
    }
    model._hif4_patch_info = info
    return info
