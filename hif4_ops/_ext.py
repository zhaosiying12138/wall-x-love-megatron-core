"""Extension loader for compiled SM120 _hif4_C CUDA/PTX module."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_EXT: Any = None


def get_ext() -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT

    # 1. Try pre-built in-place extension inside hif4_ops/
    try:
        from . import _hif4_C  # type: ignore[attr-defined]
        _EXT = _hif4_C
        return _EXT
    except ImportError:
        pass

    # 2. Try top-level _hif4_C if built from repo root
    try:
        import _hif4_C  # type: ignore[import-not-found]
        _EXT = _hif4_C
        return _EXT
    except ImportError:
        pass

    # 3. JIT compile fallback using CUDA 13.3 + SM120a
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.3")
    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent / "csrc"
    sources = [
        str(csrc_dir / "hif4_torch_bind.cpp"),
        str(csrc_dir / "hif4_quant_kernels.cu"),
        str(csrc_dir / "hif4_gemm_sm120.cu"),
        str(csrc_dir / "hif4_fused_ops.cu"),
        str(csrc_dir / "hif4_compound_sm120.cu"),
    ]
    _EXT = load(
        name="_hif4_C",
        sources=sources,
        extra_include_paths=[str(csrc_dir)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-lineinfo",
        ],
        verbose=False,
    )
    return _EXT
