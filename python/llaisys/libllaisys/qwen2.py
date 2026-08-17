from ctypes import POINTER, c_uint8, c_void_p, c_size_t, c_ssize_t, c_int, c_int64
from .llaisys_types import llaisysDataType_t, llaisysDeviceType_t
from .llaisys_types import LlaisysQwen2Meta, LlaisysQwen2Weights

LlaisysQwen2Model_t = c_void_p

def load_qwen2(lib):
    # struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
    #     const LlaisysQwen2Meta *meta, llaisysDeviceType_t device,
    #     int *device_ids, int ndevice);
    lib.llaisysQwen2ModelCreate.argtypes = [
        POINTER(LlaisysQwen2Meta),  # meta 指针
        llaisysDeviceType_t,        # device
        POINTER(c_int),             # device_ids
        c_int,                      # ndevice
    ]
    lib.llaisysQwen2ModelCreate.restype = LlaisysQwen2Model_t

    lib.llaisysQwen2ModelDestroy.argtypes = [LlaisysQwen2Model_t]
    lib.llaisysQwen2ModelDestroy.restype = None

    lib.llaisysQwen2ModelWeights.argtypes = [LlaisysQwen2Model_t]
    lib.llaisysQwen2ModelWeights.restype = POINTER(LlaisysQwen2Weights)  # 返回结构体指针

    lib.llaisysQwen2ModelInfer.argtypes = [
        LlaisysQwen2Model_t, POINTER(c_int64), c_size_t
    ]
    lib.llaisysQwen2ModelInfer.restype = c_int64