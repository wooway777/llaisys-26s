import ctypes
from ctypes import Structure, POINTER, c_size_t, c_float, c_int64
from enum import IntEnum


# Device Type enum
class DeviceType(IntEnum):
    CPU = 0
    NVIDIA = 1
    COUNT = 2


llaisysDeviceType_t = ctypes.c_int


# Data Type enum
class DataType(IntEnum):
    INVALID = 0
    BYTE = 1
    BOOL = 2
    I8 = 3
    I16 = 4
    I32 = 5
    I64 = 6
    U8 = 7
    U16 = 8
    U32 = 9
    U64 = 10
    F8 = 11
    F16 = 12
    F32 = 13
    F64 = 14
    C16 = 15
    C32 = 16
    C64 = 17
    C128 = 18
    BF16 = 19


llaisysDataType_t = ctypes.c_int


# Memory Copy Kind enum
class MemcpyKind(IntEnum):
    H2H = 0
    H2D = 1
    D2H = 2
    D2D = 3


llaisysMemcpyKind_t = ctypes.c_int

# Stream type (opaque pointer)
llaisysStream_t = ctypes.c_void_p

# Opaque tensor handle (same as llaisysTensor_t in tensor.py; redefined here
# to avoid a circular import)
llaisysTensor_t = ctypes.c_void_p

class LlaisysQwen2Meta(Structure):
    _fields_ = [
        ("dtype",     llaisysDataType_t),
        ("nlayer",    c_size_t),
        ("hs",        c_size_t),
        ("nh",        c_size_t),
        ("nkvh",      c_size_t),
        ("dh",        c_size_t),
        ("di",        c_size_t),
        ("maxseq",    c_size_t),
        ("voc",       c_size_t),
        ("epsilon",   c_float),
        ("theta",     c_float),
        ("end_token", c_int64),
    ]

class LlaisysQwen2Weights(Structure):
    _fields_ = [
        ("in_embed",   llaisysTensor_t),           # 单个句柄
        ("out_embed",  llaisysTensor_t),
        ("out_norm_w", llaisysTensor_t),
        ("attn_norm_w", POINTER(llaisysTensor_t)), # 指针数组
        ("attn_q_w",    POINTER(llaisysTensor_t)),
        ("attn_q_b",    POINTER(llaisysTensor_t)),
        ("attn_k_w",    POINTER(llaisysTensor_t)),
        ("attn_k_b",    POINTER(llaisysTensor_t)),
        ("attn_v_w",    POINTER(llaisysTensor_t)),
        ("attn_v_b",    POINTER(llaisysTensor_t)),
        ("attn_o_w",    POINTER(llaisysTensor_t)),
        ("mlp_norm_w",  POINTER(llaisysTensor_t)),
        ("mlp_gate_w",  POINTER(llaisysTensor_t)),
        ("mlp_up_w",    POINTER(llaisysTensor_t)),
        ("mlp_down_w",  POINTER(llaisysTensor_t)),
    ]


__all__ = [
    "llaisysDeviceType_t",
    "DeviceType",
    "llaisysDataType_t",
    "DataType",
    "llaisysMemcpyKind_t",
    "MemcpyKind",
    "llaisysStream_t",  
    "LlaisysQwen2Meta",
    "LlaisysQwen2Weights",
]
