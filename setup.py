# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


ROOT = Path(__file__).resolve().parent


def nvcc_threads():
    return ["--threads", os.getenv("NVCC_THREADS", "16")]


def arch_flags():
    assert CUDA_HOME is not None, "CUDA_HOME is required to build FlashKDA-Forge"
    return ["-gencode", "arch=compute_90a,code=sm_90a"]


setup(
    name="flashkda-forge",
    version=os.getenv("FLASHKDA_FORGE_VERSION", "0.11.0"),
    description="Independent FlashKDA-compatible V11 CUDA/PTX research implementation for SM90a",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="MIT",
    license_files=("LICENSE",),
    python_requires=">=3.10",
    packages=["flashkda_forge", "flash_kda"],
    ext_modules=[
        CUDAExtension(
            name="flashkda_C",
            sources=[str(ROOT / "csrc" / "flashkda_cuda.cu")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-lineinfo",
                    "-Xptxas=-v",
                    *nvcc_threads(),
                    *arch_flags(),
                ],
            },
            extra_link_args=["-lcuda"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
