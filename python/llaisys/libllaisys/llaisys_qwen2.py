# 作业3：Qwen2 模型 C API 的 ctypes 绑定。
# 把 include/llaisys/models/qwen2.h 里的结构体和函数映射成 Python 可调用对象。
from ctypes import POINTER, Structure, c_float, c_int, c_int64, c_size_t, c_void_p

from .llaisys_types import llaisysDataType_t, llaisysDeviceType_t
from .tensor import llaisysTensor_t


# 超参数结构体：对应 C 里的 LlaisysQwen2Meta
class LlaisysQwen2Meta(Structure):
    _fields_ = [
        ("dtype", llaisysDataType_t),  # 权重精度（BF16）
        ("nlayer", c_size_t),          # 层数
        ("hs", c_size_t),              # hidden size
        ("nh", c_size_t),              # Q 头数
        ("nkvh", c_size_t),            # KV 头数（GQA）
        ("dh", c_size_t),              # 每头维度
        ("di", c_size_t),              # MLP 中间维度
        ("maxseq", c_size_t),          # 最大序列长度
        ("voc", c_size_t),             # 词表大小
        ("epsilon", c_float),          # rms_norm eps
        ("theta", c_float),            # rope theta
        ("end_token", c_int64),        # EOS token id
    ]


# 权重结构体：对应 C 里的 LlaisysQwen2Weights。
# 每层权重是指针数组，用 POINTER(llaisysTensor_t) 表示，Python 里用 w.attn_q_w[l] 取第 l 层。
class LlaisysQwen2Weights(Structure):
    _fields_ = [
        ("in_embed", llaisysTensor_t),   # 输入词表
        ("out_embed", llaisysTensor_t),  # lm_head
        ("out_norm_w", llaisysTensor_t), # 最终归一化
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
    """给动态库绑定 Qwen2 相关的 4 个 C 函数。"""
    # 创建模型：传入 meta 指针，返回不透明模型句柄
    lib.llaisysQwen2ModelCreate.argtypes = [
        POINTER(LlaisysQwen2Meta),  # meta
        llaisysDeviceType_t,        # device
        POINTER(c_int),             # device_ids
        c_int,                      # ndevice
    ]
    lib.llaisysQwen2ModelCreate.restype = c_void_p

    # 销毁模型
    lib.llaisysQwen2ModelDestroy.argtypes = [c_void_p]
    lib.llaisysQwen2ModelDestroy.restype = None

    # 取权重结构体（.contents 后可用 w.xxx 访问每个张量指针）
    lib.llaisysQwen2ModelWeights.argtypes = [c_void_p]
    lib.llaisysQwen2ModelWeights.restype = POINTER(LlaisysQwen2Weights)

    # 推理：喂 token id 数组，返回下一个 token id
    lib.llaisysQwen2ModelInfer.argtypes = [c_void_p, POINTER(c_int64), c_size_t]
    lib.llaisysQwen2ModelInfer.restype = c_int64
