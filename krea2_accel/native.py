"""Windows loader for the libraries built by scripts/build.ps1."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path


DLL_DIR = Path(__file__).resolve().parent / "native"
LIBRARIES = (
    "cublasLt64_13_8.dll", "mx.dll", "half.dll", "rms.dll", "rms-qkv.dll",
    "key-mean.dll", "sage-prefetch.dll", "sage-postprocess.dll",
    "krea-fc1.dll", "krea-qkv.dll",
)


@lru_cache(maxsize=len(LIBRARIES))
def library(name):
    return ct.CDLL(str(DLL_DIR / name))


def preflight():
    missing = [name for name in LIBRARIES if not (DLL_DIR / name).is_file()]
    if missing:
        raise OSError(f"Run scripts/build.ps1 to build {', '.join(missing)}")
    for name in LIBRARIES:
        if name != "cublasLt64_13_8.dll":
            library(name)
