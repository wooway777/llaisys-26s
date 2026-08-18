from ctypes import POINTER, Structure, c_char_p, c_float, c_int, c_int64, c_size_t, c_void_p

from ..llaisys_types import llaisysDataType_t, llaisysDeviceType_t

# Handle type
llaisysQwen2Model_t = c_void_p


# === 与 include/llaisys/models/qwen2.h 的 LlaisysQwen2Meta 一一对应 ===
class LlaisysQwen2Meta(Structure):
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


def load_qwen2(lib):
    # Function: llaisysQwen2ModelCreate(meta*, device, device_ids*, ndevice)
    lib.llaisysQwen2ModelCreate.argtypes = [
        POINTER(LlaisysQwen2Meta),
        llaisysDeviceType_t,
        POINTER(c_int),
        c_int,
    ]
    lib.llaisysQwen2ModelCreate.restype = llaisysQwen2Model_t

    # Function: llaisysQwen2ModelDestroy(model*)
    lib.llaisysQwen2ModelDestroy.argtypes = [llaisysQwen2Model_t]
    lib.llaisysQwen2ModelDestroy.restype = None

    # Function: llaisysQwen2ModelLoadWeight(model*, name*, data*)
    lib.llaisysQwen2ModelLoadWeight.argtypes = [
        llaisysQwen2Model_t,
        c_char_p,
        c_void_p,
    ]
    lib.llaisysQwen2ModelLoadWeight.restype = None

    # Function: llaisysQwen2ModelReset(model*)
    lib.llaisysQwen2ModelReset.argtypes = [llaisysQwen2Model_t]
    lib.llaisysQwen2ModelReset.restype = None

    # Function: llaisysQwen2ModelInfer(model*, token_ids*, ntoken) -> int64
    lib.llaisysQwen2ModelInfer.argtypes = [
        llaisysQwen2Model_t,
        POINTER(c_int64),
        c_size_t,
    ]
    lib.llaisysQwen2ModelInfer.restype = c_int64

    # Function: llaisysQwen2ModelStep(model*, token_id) -> int64
    lib.llaisysQwen2ModelStep.argtypes = [llaisysQwen2Model_t, c_int64]
    lib.llaisysQwen2ModelStep.restype = c_int64
