import sys
sys.path.insert(0, r"F:\LM\llaisys\python")

from llaisys.models.qwen2 import Qwen2 

m = Qwen2("./deepseek_model")
# 取一个短序列，直接调用内部 forward 看 logits
import ctypes
import numpy as np
seq = [101, 102, 103]  # 任意 token id
input_array = (ctypes.c_int64 * len(seq))(*seq)
logits = (ctypes.c_float * m._vocab_size)()
from ..libllaisys import LIB_LLAISYS
LIB_LLAISYS.llaisysQwen2ModelForward(m._handle, input_array, len(seq), logits)
logits_np = np.array(logits)
print("max logit:", logits_np.max(), "min:", logits_np.min())