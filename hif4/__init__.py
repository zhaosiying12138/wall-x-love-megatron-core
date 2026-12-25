"""SM120 HiFloat4 (HiF4) WallOssMcore integration, ablations, and 10k evaluation suite."""

from .hif4_linear import (
    HiF4DotProductAttention,
    HiF4PatchedLayerNormLinear,
    HiF4PatchedLinear,
    HiF4PatchedRowLinear,
    HiF4RecipeConfig,
    patch_walloss_hif4,
)

__all__ = [
    "HiF4RecipeConfig",
    "HiF4PatchedLayerNormLinear",
    "HiF4PatchedRowLinear",
    "HiF4PatchedLinear",
    "HiF4DotProductAttention",
    "patch_walloss_hif4",
]
