import ctypes
import os
from enum import IntEnum

_dir = os.path.dirname(__file__)
_pyd_path = os.path.join(_dir, 'llaisys.cp313-win_amd64.pyd')
LIB_LLAISYS = ctypes.CDLL(_pyd_path)
LIB_LLAISYS.llaisysAdd.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
LIB_LLAISYS.llaisysArgmax.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
LIB_LLAISYS.llaisysEmbedding.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

# ---------- 枚举 (IntEnum，确保相等性) ----------
class DataType(IntEnum):
    INVALID = 0; BYTE=1; BOOL=2; I8=3; I16=4; I32=5; I64=6
    U8=7; U16=8; U32=9; U64=10; F8=11; F16=12; F32=13; F64=14
    C16=15; C32=16; C64=17; C128=18; BF16=19

class DeviceType(IntEnum):
    CPU=0; NVIDIA=1

class MemcpyKind(IntEnum):
    H2H=0; H2D=1; D2H=2; D2D=3

llaisysStream_t = ctypes.c_void_p
llaisysTensor_t = ctypes.c_void_p
llaisysDataType_t = DataType
llaisysDeviceType_t = DeviceType
llaisysMemcpyKind_t = MemcpyKind

# ---------- Runtime API 结构体 ----------
class LlaisysRuntimeAPI(ctypes.Structure):
    _fields_ = [
        ("get_device_count",   ctypes.CFUNCTYPE(ctypes.c_int)),
        ("set_device",         ctypes.CFUNCTYPE(None, ctypes.c_int)),
        ("device_synchronize", ctypes.CFUNCTYPE(None)),
        ("create_stream",      ctypes.CFUNCTYPE(ctypes.c_void_p)),
        ("destroy_stream",     ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("stream_synchronize", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("malloc_device",      ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)),
        ("free_device",        ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("malloc_host",        ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)),
        ("free_host",          ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("memcpy_sync",        ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)),
        ("memcpy_async",       ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p)),
    ]

LIB_LLAISYS.llaisysGetRuntimeAPI.restype = ctypes.POINTER(LlaisysRuntimeAPI)
LIB_LLAISYS.llaisysGetRuntimeAPI.argtypes = [ctypes.c_int]

# ---------- 张量 API 签名 ----------
LIB_LLAISYS.tensorCreate.restype = ctypes.c_void_p
LIB_LLAISYS.tensorView.restype = ctypes.c_void_p
LIB_LLAISYS.tensorPermute.restype = ctypes.c_void_p
LIB_LLAISYS.tensorSlice.restype = ctypes.c_void_p
LIB_LLAISYS.tensorGetData.restype = ctypes.c_void_p

LIB_LLAISYS.tensorGetNdim.restype = ctypes.c_size_t
LIB_LLAISYS.tensorGetDeviceId.restype = ctypes.c_int
LIB_LLAISYS.tensorIsContiguous.restype = ctypes.c_uint8
LIB_LLAISYS.tensorGetDataType.restype = ctypes.c_int
LIB_LLAISYS.tensorGetDeviceType.restype = ctypes.c_int

LIB_LLAISYS.tensorDestroy.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorLoad.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
LIB_LLAISYS.tensorDebug.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorIsContiguous.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorGetNdim.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorGetDeviceId.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorGetDataType.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorGetDeviceType.argtypes = [ctypes.c_void_p]
LIB_LLAISYS.tensorGetData.argtypes = [ctypes.c_void_p]

LIB_LLAISYS.tensorGetShape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
LIB_LLAISYS.tensorGetStrides.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ssize_t)]

LIB_LLAISYS.tensorView.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
LIB_LLAISYS.tensorPermute.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
LIB_LLAISYS.tensorSlice.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
# ---------- 模型 API 结构体 ----------
class LlaisysQwen2Config(ctypes.Structure):
    _fields_ = [
        ("num_layers",        ctypes.c_int),
        ("hidden_dim",        ctypes.c_int),
        ("num_heads",         ctypes.c_int),
        ("num_kv_heads",      ctypes.c_int),
        ("head_dim",          ctypes.c_int),
        ("intermediate_size", ctypes.c_int),
        ("vocab_size",        ctypes.c_int),
        ("max_seq_len",       ctypes.c_int),
        ("epsilon",           ctypes.c_float),
        ("theta",             ctypes.c_float),
        ("dtype",             ctypes.c_int),
    ]

LlaisysQwen2ModelHandle = ctypes.c_void_p

LIB_LLAISYS.llaisysQwen2ModelCreate.restype = LlaisysQwen2ModelHandle
LIB_LLAISYS.llaisysQwen2ModelCreate.argtypes = [
    ctypes.POINTER(LlaisysQwen2Config), 
    ctypes.c_int,                        
    ctypes.POINTER(ctypes.c_int),         
    ctypes.c_int,                         
]

LIB_LLAISYS.llaisysQwen2ModelDestroy.argtypes = [LlaisysQwen2ModelHandle]

LIB_LLAISYS.llaisysQwen2ModelLoadWeight.argtypes = [
    LlaisysQwen2ModelHandle,             
    ctypes.c_char_p,                    
    ctypes.c_void_p,                       
    ctypes.POINTER(ctypes.c_int64),       
    ctypes.c_int,                         
]

LIB_LLAISYS.llaisysQwen2ModelForward.argtypes = [
    LlaisysQwen2ModelHandle,             
    ctypes.POINTER(ctypes.c_int64),      
    ctypes.c_int,                        
    ctypes.POINTER(ctypes.c_float),       
]

LIB_LLAISYS.llaisysQwen2ModelResetKVCache.argtypes = [LlaisysQwen2ModelHandle]