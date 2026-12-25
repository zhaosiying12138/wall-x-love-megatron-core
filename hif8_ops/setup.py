from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"

setup(
    name="hif8_ops",
    version="0.1.0",
    description="First-principles SM120 HiFloat8 (HiF8) operator library",
    packages=["hif8_ops"],
    package_dir={"hif8_ops": "."},
    ext_modules=[
        CUDAExtension(
            name="_hif8_C",
            sources=[
                str(CSRC / "hif8_torch_bind.cpp"),
                str(CSRC / "hif8_quant_kernels.cu"),
                str(CSRC / "hif8_gemm_sm120.cu"),
                str(CSRC / "hif8_fused_ops.cu"),
            ],
            include_dirs=[str(CSRC)],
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
