from llaisys.models.qwen2 import Qwen2
import ctypes
import numpy as np

m = Qwen2("./deepseek_model")
seq = [1, 2, 3]
input_array = (ctypes.c_int64 * len(seq))(*seq)
logits = (ctypes.c_float * m._vocab_size)()

from llaisys.libllaisys import LIB_LLAISYS
LIB_LLAISYS.llaisysQwen2ModelResetKVCache(m._handle)
LIB_LLAISYS.llaisysQwen2ModelForward(m._handle, input_array, len(seq), logits)

logits_np = np.array(logits)
print("Logits shape:", logits_np.shape)
print("Max logit:", logits_np.max(), "at index", logits_np.argmax())
print("Min logit:", logits_np.min())
print("First 10 logit values:", logits_np[:10])
print("EOS token id:", m._eos_token)
print("EOS logit:", logits_np[m._eos_token])