import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.3")

THIS_DIR = Path(__file__).resolve().parent
CSRC_DIR = THIS_DIR / "csrc"

sources = [
    str(CSRC_DIR / "hif4_torch_bind.cpp"),
    str(CSRC_DIR / "hif4_quant_kernels.cu"),
    str(CSRC_DIR / "hif4_gemm_sm120.cu"),
    str(CSRC_DIR / "hif4_fused_ops.cu"),
    str(CSRC_DIR / "hif4_compound_sm120.cu"),
]

setup(
    name="hif4_ops_ext",
    ext_modules=[
        CUDAExtension(
            name="_hif4_C",
            sources=sources,
            include_dirs=[str(CSRC_DIR)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "-gencode=arch=compute_120a,code=sm_120a",
                    "-lineinfo",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
