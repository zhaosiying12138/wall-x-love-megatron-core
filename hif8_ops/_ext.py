import os
from pathlib import Path

_EXT = None


def get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT

    try:
        from . import _hif8_C as ext  # type: ignore

        _EXT = ext
        return _EXT
    except ImportError:
        pass

    try:
        import _hif8_C as ext  # type: ignore

        _EXT = ext
        return _EXT
    except ImportError:
        pass

    # Fallback: JIT compile via torch.utils.cpp_extension.load
    if "CUDA_HOME" not in os.environ and os.path.isdir("/usr/local/cuda-13.3"):
        os.environ["CUDA_HOME"] = "/usr/local/cuda-13.3"

    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc"
    build_dir = Path(__file__).resolve().parent / "build" / "jit"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="_hif8_C",
        sources=[
            str(csrc / "hif8_torch_bind.cpp"),
            str(csrc / "hif8_quant_kernels.cu"),
            str(csrc / "hif8_gemm_sm120.cu"),
            str(csrc / "hif8_fused_ops.cu"),
        ],
        extra_include_paths=[str(csrc)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-lineinfo",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )
    return _EXT
