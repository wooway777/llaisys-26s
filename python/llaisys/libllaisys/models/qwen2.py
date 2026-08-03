from ctypes import (
    POINTER,
    Structure,
    c_float,
    c_int,
    c_int64,
    c_size_t,
    c_void_p,
)

from ..llaisys_types import (
    llaisysDataType_t,
    llaisysDeviceType_t,
)
from ..tensor import llaisysTensor_t


# Qwen2 模型的不透明 C 指针。
llaisysQwen2Model_t = c_void_p


class LlaisysQwen2Meta(Structure):
    """与 include/llaisys/models/qwen2.h 中的结构保持一致。"""

    _fields_ = [
        ("dtype", llaisysDataType_t),
        ("nlayer", c_size_t),
        ("hs", c_size_t),
        ("nh", c_size_t),
        ("nkvh", c_size_t),
        ("dh", c_size_t),
        ("di", c_size_t),
        ("maxseq", c_size_t),
        ("voc", c_size_t),
        ("epsilon", c_float),
        ("theta", c_float),
        ("end_token", c_int64),
    ]


class LlaisysQwen2Weights(Structure):
    """保存模型所有权重张量的非拥有型句柄。"""

    _fields_ = [
        ("in_embed", llaisysTensor_t),
        ("out_embed", llaisysTensor_t),
        ("out_norm_w", llaisysTensor_t),
        ("attn_norm_w", POINTER(llaisysTensor_t)),
        ("attn_q_w", POINTER(llaisysTensor_t)),
        ("attn_q_b", POINTER(llaisysTensor_t)),
        ("attn_k_w", POINTER(llaisysTensor_t)),
        ("attn_k_b", POINTER(llaisysTensor_t)),
        ("attn_v_w", POINTER(llaisysTensor_t)),
        ("attn_v_b", POINTER(llaisysTensor_t)),
        ("attn_o_w", POINTER(llaisysTensor_t)),
        ("mlp_norm_w", POINTER(llaisysTensor_t)),
        ("mlp_gate_w", POINTER(llaisysTensor_t)),
        ("mlp_up_w", POINTER(llaisysTensor_t)),
        ("mlp_down_w", POINTER(llaisysTensor_t)),
    ]


def load_qwen2(lib):
    """为共享库中的 Qwen2 C API 设置 ctypes 函数签名。"""

    lib.llaisysQwen2ModelCreate.argtypes = [
        POINTER(LlaisysQwen2Meta),
        llaisysDeviceType_t,
        POINTER(c_int),
        c_int,
    ]
    lib.llaisysQwen2ModelCreate.restype = llaisysQwen2Model_t

    lib.llaisysQwen2ModelDestroy.argtypes = [
        llaisysQwen2Model_t,
    ]
    lib.llaisysQwen2ModelDestroy.restype = None

    lib.llaisysQwen2ModelWeights.argtypes = [
        llaisysQwen2Model_t,
    ]
    lib.llaisysQwen2ModelWeights.restype = POINTER(
        LlaisysQwen2Weights
    )

    lib.llaisysQwen2ModelInfer.argtypes = [
        llaisysQwen2Model_t,
        POINTER(c_int64),
        c_size_t,
    ]
    lib.llaisysQwen2ModelInfer.restype = c_int64


__all__ = [
    "llaisysQwen2Model_t",
    "LlaisysQwen2Meta",
    "LlaisysQwen2Weights",
    "load_qwen2",
]
