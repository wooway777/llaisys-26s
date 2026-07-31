import numpy as np
import ctypes
from pathlib import Path
import safetensors
import json
from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType, DataType, LlaisysQwen2Config, LlaisysQwen2ModelHandle
import struct

def bf16_bytes_to_fp16_bytes(bf16_data: bytes) -> bytes:
    """将 bfloat16 原始字节转换为 float16 原始字节"""
    u16 = np.frombuffer(bf16_data, dtype=np.uint16).astype(np.uint32)
    f32 = (u16 << 16).view(np.float32)
    max_val = np.float16(65504.0)
    f32 = np.clip(f32, -max_val, max_val)
    f16 = f32.astype(np.float16)
    return f16.tobytes()

def convert_to_fp16_bytes(raw: bytes, dtype_str: str, shape: list) -> bytes:
    dtype_upper = dtype_str.upper()
    if dtype_upper in ("FLOAT16", "F16"):
        return raw
    elif dtype_upper in ("BFLOAT16", "BF16"):
        return bf16_bytes_to_fp16_bytes(raw)
    elif dtype_upper in ("FLOAT32", "F32"):
        num_elements = int(np.prod(shape))
        f32_arr = np.frombuffer(raw, dtype=np.float32, count=num_elements)
        max_val = np.float16(65504.0)
        f32_arr = np.clip(f32_arr, -max_val, max_val)
        return f32_arr.astype(np.float16).tobytes()
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")

class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)

        with open(model_path / "config.json", "r") as f:
            config = json.load(f)

        cfg = LlaisysQwen2Config()
        cfg.num_layers = config["num_hidden_layers"]
        cfg.hidden_dim = config["hidden_size"]
        cfg.num_heads = config["num_attention_heads"]
        cfg.num_kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
        cfg.head_dim = cfg.hidden_dim // cfg.num_heads
        cfg.intermediate_size = config["intermediate_size"]
        cfg.vocab_size = config["vocab_size"]
        cfg.max_seq_len = min(config.get("max_position_embeddings", 2048), 2048)
        cfg.epsilon = config["rms_norm_eps"]
        cfg.theta = config.get("rope_theta", 10000.0)

        cfg.dtype = DataType.F16

        self._handle = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(cfg), device, None, 0
        )

        self._vocab_size = cfg.vocab_size
        self._eos_token = config.get("eos_token_id", 151643)
        self._buffers = []

        for file in sorted(model_path.glob("*.safetensors")):
            with open(file, "rb") as f:
                header_len_bytes = f.read(8)
                header_len = struct.unpack("<Q", header_len_bytes)[0]
                header = json.loads(f.read(header_len))

                for name_, info in header.items():
                    if name_ == "__metadata__":
                        continue
                    shape = info["shape"]
                    dtype_str = info["dtype"]
                    start, end = info["data_offsets"]
                    f.seek(start)
                    raw_bytes = f.read(end - start)

                    data_bytes = convert_to_fp16_bytes(raw_bytes, dtype_str, shape)

                    buf = (ctypes.c_byte * len(data_bytes)).from_buffer_copy(data_bytes)
                    self._buffers.append(buf)
                    data_ptr = ctypes.cast(buf, ctypes.c_void_p)

                    shape_arr = (ctypes.c_int64 * len(shape))(*shape)
                    LIB_LLAISYS.llaisysQwen2ModelLoadWeight(
                        self._handle,
                        name_.encode("utf-8"),
                        data_ptr,
                        shape_arr,
                        len(shape)
                    )

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = 50,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        LIB_LLAISYS.llaisysQwen2ModelResetKVCache(self._handle)

        prompt_ids = list(inputs)
        if len(prompt_ids) == 0:
            return []

        input_array = (ctypes.c_int64 * len(prompt_ids))(*prompt_ids)
        logits = (ctypes.c_float * self._vocab_size)()
        LIB_LLAISYS.llaisysQwen2ModelForward(
            self._handle, input_array, len(prompt_ids), logits
        )

        next_token = int(np.argmax(logits))
        if next_token == 0:
            next_token = self._eos_token

        generated = []
        for _ in range(max_new_tokens):
            generated.append(next_token)
            if next_token == self._eos_token:
                break
            input_array = (ctypes.c_int64 * 1)(next_token)
            logits = (ctypes.c_float * self._vocab_size)()
            LIB_LLAISYS.llaisysQwen2ModelForward(
                self._handle, input_array, 1, logits
            )
            next_token = int(np.argmax(logits))
            if next_token == 0:
                next_token = self._eos_token

        return generated