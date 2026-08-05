import os
import sys
import ctypes
from pathlib import Path

from .runtime import load_runtime
from .runtime import LlaisysRuntimeAPI
from .llaisys_types import llaisysDeviceType_t, DeviceType
from .llaisys_types import llaisysDataType_t, DataType
from .llaisys_types import llaisysMemcpyKind_t, MemcpyKind
from .llaisys_types import llaisysStream_t
from .tensor import llaisysTensor_t
from .tensor import load_tensor
from .ops import load_ops
from .qwen2 import load_qwen2
from .qwen2 import llaisysQwen2Model_t, LlaisysQwen2Meta, LlaisysQwen2Weights

_DLL_DIR_HANDLES = []


def _add_windows_dll_dirs(lib_dir: Path):
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    candidate_dirs = [lib_dir]
    for env_name in ("CUDA_PATH", "CUDA_HOME", "MUSA_HOME", "MUSA_PATH"):
        sdk_root = os.environ.get(env_name)
        if sdk_root:
            candidate_dirs.append(Path(sdk_root) / "bin")

    for directory in candidate_dirs:
        if directory.is_dir():
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(directory)))


def load_shared_library():
    lib_dir = Path(__file__).parent

    if sys.platform.startswith("linux"):
        libname = "libllaisys.so"
    elif sys.platform == "win32":
        libname = "llaisys.dll"
    elif sys.platform == "darwin":
        libname = "llaisys.dylib"
    else:
        raise RuntimeError("Unsupported platform")

    lib_path = os.path.join(lib_dir, libname)

    if not os.path.isfile(lib_path):
        raise FileNotFoundError(f"Shared library not found: {lib_path}")

    _add_windows_dll_dirs(lib_dir)
    return ctypes.CDLL(str(lib_path))


LIB_LLAISYS = load_shared_library()
load_runtime(LIB_LLAISYS)
load_tensor(LIB_LLAISYS)
load_ops(LIB_LLAISYS)
load_qwen2(LIB_LLAISYS)

__all__ = [
    "LIB_LLAISYS",
    "LlaisysRuntimeAPI",
    "llaisysStream_t",
    "llaisysTensor_t",
    "llaisysDataType_t",
    "DataType",
    "llaisysDeviceType_t",
    "DeviceType",
    "llaisysMemcpyKind_t",
    "MemcpyKind",
    "llaisysStream_t",
    "llaisysQwen2Model_t",
    "LlaisysQwen2Meta",
    "LlaisysQwen2Weights",
]
