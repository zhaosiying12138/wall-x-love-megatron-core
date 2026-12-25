"""HiFloat4 (HiF4) + HiFloat8 (HiF8) hierarchical precision hybrid patching for WallOssMcore.

Supports promoting sensitive subsets (Attention and/or Action Expert) from HiF4 to HiF8
using `hif8_ops` (`HiF8RMSNormLinear`, `HiF8SwiGLULinear`, `HiF8Linear`, `hif8_sdpa_varlen`)
while keeping bulk ViT + MoT prefix linears in HiF4 via `hif4.hif4_linear`.

Supported hybrid modes in `apply_hif4_hif8_hybrid(model, mode)`:
  - "hif4_all_attn_hif8":
      All ViT + MoT + Merger linears in HiF4; all Attention (VitBlock + MoTLayer) in HiF8.
  - "hif4_rht_all_attn_hif8":
      All ViT + MoT + Merger linears in HiF4 with block-64 Wgrad RHT; all Attention in HiF8.
  - "hif4_prefix_vit_hif8_action":
      ViT + Merger + MoT prefix linears in HiF4; Action Expert (a_qkv, a_proj, a_mlp) in HiF8;
      Attention in BF16.
  - "hif4_prefix_vit_hif8_action_attn":
      ViT + Merger + MoT prefix linears in HiF4; Action Expert in HiF8; all Attention in HiF8
      (zero BF16 GEMMs/Attentions inside Transformer blocks).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hif4.hif4_linear import (
    HiF4RecipeConfig,
    _attach_bias,
    patch_walloss_hif4,
)
from hif8_ops import HiF8Config, hif8_quantize, hif8_sdpa_varlen
from hif8_ops.nn import (
    _HiF8LinearFn,
    _HiF8RMSNormLinearFn,
    _HiF8SwiGLULinearFn,
)


# -----------------------------------------------------------------------------
# HiF8 Patched Modules (preserving exact state_dict names, tags & return types)
# -----------------------------------------------------------------------------
class HiF8PatchedLayerNormLinear(nn.Module):
    """Drop-in HiF8 replacement for Megatron-Core `TELayerNormColumnParallelLinear`."""

    def __init__(
        self,
        orig: nn.Module,
        hif8_cfg: HiF8Config,
        *,
        eps: float = 1e-6,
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
        self.hif8_cfg = hif8_cfg
        self.is_first_microbatch: Optional[bool] = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.tp_size > 1:
            from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region
            x = copy_to_tensor_model_parallel_region(x)

        if x.dtype != self.layer_norm_weight.dtype:
            x = x.to(self.layer_norm_weight.dtype)

        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias) else self.bias

        out = _HiF8RMSNormLinearFn.apply(
            x,
            self.layer_norm_weight,
            self.weight,
            bias_fwd,
            self.eps,
            self.hif8_cfg,
        )

        self.is_first_microbatch = False
        if self.te_return_bias and has_bias:
            return out, self.bias
        return out, None


class HiF8PatchedRowLinear(nn.Module):
    """Drop-in HiF8 replacement for Megatron-Core `TERowParallelLinear`."""

    def __init__(
        self,
        orig: nn.Module,
        hif8_cfg: HiF8Config,
    ) -> None:
        super().__init__()
        self.register_parameter("weight", orig.weight)
        _attach_bias(self, orig)

        self.in_features = int(orig.weight.shape[1])
        self.out_features = int(orig.weight.shape[0])
        self.te_return_bias = bool(getattr(orig, "te_return_bias", False))
        self.tp_size = int(getattr(orig, "tp_size", 1))
        self.hif8_cfg = hif8_cfg
        self.is_first_microbatch: Optional[bool] = True
        self._cached_wq: Optional[torch.Tensor] = None
        self._cached_w_version: int = -1

    def _get_cached_wq(self) -> Optional[torch.Tensor]:
        if not self.hif8_cfg.cache_weight or not self.hif8_cfg.quantize_fwd:
            return None
        w_ver = self.weight._version
        if (
            self.is_first_microbatch is False
            and self._cached_wq is not None
            and self._cached_w_version == w_ver
            and self._cached_wq.device == self.weight.device
        ):
            return self._cached_wq
        wq = hif8_quantize(
            self.weight.detach(),
            scale=self.hif8_cfg.scale,
            round_mode=self.hif8_cfg.round_mode_fwd,
            seed=self.hif8_cfg.seed + 1,
            saturate=self.hif8_cfg.saturate,
        )
        self._cached_wq = wq
        self._cached_w_version = w_ver
        return wq

    def _finish(self, out: torch.Tensor, has_bias: bool) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.tp_size > 1:
            from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
            out = reduce_from_tensor_model_parallel_region(out)
            if has_bias and not self.te_return_bias:
                out = out + self.bias.to(out.dtype)
        self.is_first_microbatch = False
        if self.te_return_bias and has_bias:
            return out, self.bias
        return out, None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias or self.tp_size > 1) else self.bias
        out = _HiF8LinearFn.apply(
            x,
            self.weight,
            bias_fwd,
            self._get_cached_wq(),
            self.hif8_cfg,
        )
        return self._finish(out, has_bias)

    def forward_swiglu(self, gate_up: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        has_bias = (self.bias is not None and self.bias.numel() > 0)
        bias_fwd = None if (self.te_return_bias or not has_bias or self.tp_size > 1) else self.bias
        out = _HiF8SwiGLULinearFn.apply(
            gate_up,
            self.weight,
            bias_fwd,
            self.hif8_cfg,
        )
        return self._finish(out, has_bias)


class HiF8PatchedLinear(nn.Module):
    """Drop-in HiF8 replacement for `torch.nn.Linear`."""

    def __init__(
        self,
        orig: nn.Linear,
        hif8_cfg: HiF8Config,
    ) -> None:
        super().__init__()
        self.register_parameter("weight", orig.weight)
        _attach_bias(self, orig)
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.hif8_cfg = hif8_cfg
        self.is_first_microbatch: Optional[bool] = True
        self._cached_wq: Optional[torch.Tensor] = None
        self._cached_w_version: int = -1

    def _get_cached_wq(self) -> Optional[torch.Tensor]:
        if not self.hif8_cfg.cache_weight or not self.hif8_cfg.quantize_fwd:
            return None
        w_ver = self.weight._version
        if (
            self.is_first_microbatch is False
            and self._cached_wq is not None
            and self._cached_w_version == w_ver
            and self._cached_wq.device == self.weight.device
        ):
            return self._cached_wq
        wq = hif8_quantize(
            self.weight.detach(),
            scale=self.hif8_cfg.scale,
            round_mode=self.hif8_cfg.round_mode_fwd,
            seed=self.hif8_cfg.seed + 1,
            saturate=self.hif8_cfg.saturate,
        )
        self._cached_wq = wq
        self._cached_w_version = w_ver
        return wq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _HiF8LinearFn.apply(
            x,
            self.weight,
            self.bias,
            self._get_cached_wq(),
            self.hif8_cfg,
        )
        self.is_first_microbatch = False
        return out


# -----------------------------------------------------------------------------
# HiF8 Varlen Attention Wrapper (MoTLayer GQA & VitBlock MHA)
# -----------------------------------------------------------------------------
class HiF8WallOssAttention(nn.Module):
    """Drop-in wrapper around `TEDotProductAttention` calling `hif8_ops.hif8_sdpa_varlen`."""

    def __init__(
        self,
        orig_attn: nn.Module,
        hif8_cfg: HiF8Config,
        *,
        softmax_scale: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.hif8_cfg = hif8_cfg
        self.softmax_scale = softmax_scale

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
        if packed_seq_params is None or attention_bias is not None:
            return self.orig_attn(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                num_splits=num_splits,
                bf16_backward=bf16_backward,
            )

        # Match TEDotProductAttention's CUDA RNG offset increment (+16) so CRN noise stays aligned
        if query.is_cuda and not torch.cuda.is_current_stream_capturing():
            dev_idx = query.device.index or 0
            g_rng = torch.cuda.default_generators[dev_idx]
            g_rng.set_offset(g_rng.get_offset() + 16)

        is_causal = "causal" in str(attn_mask_type).lower()
        out = hif8_sdpa_varlen(
            query,
            key,
            value,
            cu_seqlens_q=packed_seq_params.cu_seqlens_q,
            cu_seqlens_k=packed_seq_params.cu_seqlens_kv,
            max_seqlen_q=packed_seq_params.max_seqlen_q,
            max_seqlen_k=packed_seq_params.max_seqlen_kv,
            causal=is_causal,
            softmax_scale=self.softmax_scale,
            config=self.hif8_cfg,
        )
        # TEDotProductAttention thd convention returns 2D [T, H_q * D]
        return out.reshape(out.shape[0], -1)


# -----------------------------------------------------------------------------
# Hybrid Patchers (HiF4 Bulk + HiF8 Attention / Action Expert)
# -----------------------------------------------------------------------------
def _patch_hif8_mlp_swiglu(mlp: nn.Module, hif8_cfg: HiF8Config) -> None:
    mlp.linear_fc1 = HiF8PatchedLayerNormLinear(mlp.linear_fc1, hif8_cfg, eps=1e-6)
    mlp.linear_fc2 = HiF8PatchedRowLinear(mlp.linear_fc2, hif8_cfg)

    def _hif8_mlp_forward(hidden_states: torch.Tensor, per_token_scale: Optional[torch.Tensor] = None, **kwargs):
        gate_up, bias_parallel = mlp.linear_fc1(hidden_states)
        if bias_parallel is not None:
            gate_up = gate_up + bias_parallel
        if per_token_scale is not None:
            g, u = gate_up.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()) * per_token_scale.unsqueeze(-1).float()
            return mlp.linear_fc2(act.to(hidden_states.dtype))
        if mlp.linear_fc2._forward_hooks:
            g, u = gate_up.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(hidden_states.dtype)
            return mlp.linear_fc2(act)
        return mlp.linear_fc2.forward_swiglu(gate_up)

    mlp.forward = _hif8_mlp_forward


HYBRID_MODES = (
    "hif4_all_attn_hif8",
    "hif4_rht_all_attn_hif8",
    "hif4_prefix_vit_hif8_action",
    "hif4_prefix_vit_hif8_action_attn",
)


def apply_hif4_hif8_hybrid(
    model: nn.Module,
    mode: str,
    *,
    hif8_cfg: Optional[HiF8Config] = None,
    recompute_attn: bool = True,
    rht_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Patch `WallOssMcore` in-place with a hierarchical HiF4 + HiF8 hybrid precision layout.

    Args:
        model: `WallOssMcore` instance.
        mode: One of `HYBRID_MODES`.
        hif8_cfg: Optional `HiF8Config` override (defaults to `hybrid` fwd, `sr` bwd, `quantize_sdpa_grads=True`).
        recompute_attn: Enable selective `core_attn` activation checkpointing when patching HiF8 attention.
        rht_mode: Optional RHT override for HiF4 linears (`"none"`, `"wgrad"`, `"all"`).
    """
    if mode not in HYBRID_MODES:
        raise ValueError(f"Unknown hybrid mode={mode!r}; expected one of {HYBRID_MODES}")

    cfg8 = hif8_cfg or HiF8Config(
        round_mode_fwd="hybrid",
        round_mode_bwd="sr",
        quantize_fwd=True,
        quantize_dgrad=True,
        quantize_wgrad=True,
        quantize_sdpa_grads=True,
        cache_weight=True,
    )

    hif8_action = mode in ("hif4_prefix_vit_hif8_action", "hif4_prefix_vit_hif8_action_attn")
    hif8_attn = mode in ("hif4_all_attn_hif8", "hif4_rht_all_attn_hif8", "hif4_prefix_vit_hif8_action_attn")

    eff_rht = rht_mode if rht_mode is not None else ("wgrad" if mode == "hif4_rht_all_attn_hif8" else "none")

    # Patch ViT + Merger + MoT Prefix (and Action Expert when not promoted to HiF8) with HiF4
    # Note: when hif8_action=True, keep merger in HiF4 too (linear_scope="prefix_vit" leaves merger BF16,
    # so we patch prefix_vit with HiF4 and patch merger explicitly in HiF4 as well if desired; using
    # prefix_vit + explicit merger HiF4 ensures zero BF16 GEMMs inside VisionTower!).
    if hif8_action:
        hif4_recipe = HiF4RecipeConfig(
            linear_scope="prefix_vit",
            quantize_attention=False,
            quantize_grad=True,
            rht_mode=eff_rht,
            sr_mode="none",
        )
        patch_info = patch_walloss_hif4(model, hif4_recipe)
        # Also patch VisionTower merger in HiF4 so only Action Expert (and optional Attn) are HiF8
        from hif4.hif4_linear import HiF4PatchedLinear
        h4_cfg = hif4_recipe.to_hif4_config()
        use_compound = hif4_recipe.can_use_compound_fusion()
        model.visual.merger_fc1 = HiF4PatchedLinear(model.visual.merger_fc1, h4_cfg, use_compound=use_compound)
        model.visual.merger_fc2 = HiF4PatchedLinear(model.visual.merger_fc2, h4_cfg, use_compound=use_compound)
        patch_info["quantized_linears"].extend(["visual.merger_fc1", "visual.merger_fc2"])
        patch_info["quantized_linears_count"] = len(patch_info["quantized_linears"])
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
    else:
        hif4_recipe = HiF4RecipeConfig(
            linear_scope="all_linear",
            quantize_attention=False,
            quantize_grad=True,
            rht_mode=eff_rht,
            sr_mode="none",
        )
        patch_info = patch_walloss_hif4(model, hif4_recipe)

    hif8_linears: List[str] = []
    hif8_attns: List[str] = []

    if hif8_action:
        for l_idx, lyr in enumerate(model.layers):
            lyr.a_qkv = HiF8PatchedLayerNormLinear(lyr.a_qkv, cfg8, eps=1e-6)
            lyr.a_proj = HiF8PatchedRowLinear(lyr.a_proj, cfg8)
            _patch_hif8_mlp_swiglu(lyr.a_mlp, cfg8)
            hif8_linears.extend([
                f"layers.{l_idx}.a_qkv",
                f"layers.{l_idx}.a_proj",
                f"layers.{l_idx}.a_mlp.linear_fc1",
                f"layers.{l_idx}.a_mlp.linear_fc2",
            ])

    if hif8_attn:
        for b_idx, blk in enumerate(model.visual.blocks):
            blk.attn = HiF8WallOssAttention(blk.attn, cfg8)
            if recompute_attn:
                blk.checkpoint_attn = True
            hif8_attns.append(f"visual.blocks.{b_idx}.attn")
        for l_idx, lyr in enumerate(model.layers):
            lyr.attn = HiF8WallOssAttention(lyr.attn, cfg8)
            if recompute_attn:
                lyr.checkpoint_attn = True
            hif8_attns.append(f"layers.{l_idx}.attn")

    info = {
        "hybrid_mode": mode,
        "hif4_recipe": patch_info["recipe"],
        "hif4_linears_count": patch_info["quantized_linears_count"],
        "hif4_linears": patch_info["quantized_linears"],
        "hif8_config": {
            "round_mode_fwd": cfg8.round_mode_fwd,
            "round_mode_bwd": cfg8.round_mode_bwd,
            "quantize_dgrad": cfg8.quantize_dgrad,
            "quantize_wgrad": cfg8.quantize_wgrad,
            "quantize_sdpa_grads": cfg8.quantize_sdpa_grads,
            "cache_weight": cfg8.cache_weight,
        },
        "hif8_linears_count": len(hif8_linears),
        "hif8_linears": hif8_linears,
        "hif8_attns_count": len(hif8_attns),
        "hif8_attns": hif8_attns,
        "recompute_attn": bool(recompute_attn and hif8_attn),
    }
    model._hif4_hif8_hybrid_info = info
    return info


__all__ = [
    "HYBRID_MODES",
    "HiF8PatchedLayerNormLinear",
    "HiF8PatchedRowLinear",
    "HiF8PatchedLinear",
    "HiF8WallOssAttention",
    "apply_hif4_hif8_hybrid",
]
