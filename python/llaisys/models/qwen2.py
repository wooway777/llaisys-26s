from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from typing import Dict, Sequence, Tuple

import ctypes
import numpy as np

from ..libllaisys import LIB_LLAISYS, DeviceType, DataType
from ..libllaisys._qwen2 import LlaisysQwen2Meta, LlaisysQwen2Weights


_DTYPE_NBYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

_ST_TO_NUMPY = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "F16": np.uint16,  # raw bits; C 侧按 F16/BF16 解释
    "BF16": np.uint16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
    "I64": np.int64,
    "U64": np.uint64,
    "F64": np.float64,
}


def _torch_dtype_to_llaisys(name: str) -> DataType:
    name = (name or "bfloat16").lower()
    if name in ("bfloat16", "bf16"):
        return DataType.BF16
    if name in ("float16", "fp16", "half"):
        return DataType.F16
    if name in ("float32", "fp32", "float"):
        return DataType.F32
    raise ValueError(f"unsupported torch_dtype in config: {name}")


def _open_safetensors(
    path: Path,
) -> Tuple[Dict[str, Tuple[str, Tuple[int, ...], memoryview]], mmap.mmap]:
    """Parse safetensors via raw header/bytes only (no PyTorch)."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        header_len = struct.unpack_from("<Q", mm, 0)[0]
        header = json.loads(mm[8 : 8 + header_len])
        data_base = 8 + header_len
        out: Dict[str, Tuple[str, Tuple[int, ...], memoryview]] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            raw = memoryview(mm)[data_base + start : data_base + end]
            expected = int(np.prod(shape)) * _DTYPE_NBYTES[dtype]
            if len(raw) != expected:
                raise ValueError(
                    f"{name}: byte size mismatch, got {len(raw)}, expect {expected}"
                )
            out[name] = (dtype, shape, raw)
        return out, mm
    except Exception:
        mm.close()
        raise


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self.model_path = Path(model_path)
        self.device = device
        self.device_id = 0
        self._model = None

        config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        gen_cfg_path = self.model_path / "generation_config.json"
        gen_cfg = {}
        if gen_cfg_path.is_file():
            gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))

        hs = int(config["hidden_size"])
        nh = int(config["num_attention_heads"])
        nkvh = int(config["num_key_value_heads"])
        if hs % nh != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        self.meta = LlaisysQwen2Meta()
        self.meta.dtype = int(_torch_dtype_to_llaisys(config.get("torch_dtype", "bfloat16")))
        self.meta.nlayer = int(config["num_hidden_layers"])
        self.meta.hs = hs
        self.meta.nh = nh
        self.meta.nkvh = nkvh
        self.meta.dh = hs // nh
        self.meta.di = int(config["intermediate_size"])
        self.meta.maxseq = int(config.get("max_position_embeddings", 32768))
        self.meta.voc = int(config["vocab_size"])
        self.meta.epsilon = float(config.get("rms_norm_eps", 1e-6))
        self.meta.theta = float(config.get("rope_theta", 10000.0))
        self.meta.end_token = int(
            gen_cfg.get("eos_token_id", config.get("eos_token_id", 151643))
        )

        device_ids = (ctypes.c_int * 1)(self.device_id)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(self.meta),
            int(device),
            device_ids,
            1,
        )
        if not self._model:
            raise RuntimeError("llaisysQwen2ModelCreate failed")

        weights_ptr = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
        self._weights = ctypes.cast(weights_ptr, ctypes.POINTER(LlaisysQwen2Weights)).contents
        self._mmaps: list[mmap.mmap] = []
        self._load_weights()
        # 权重已 memcpy 进 C 张量，可释放文件映射
        self._release_mmaps()

    def _release_mmaps(self):
        for mm in getattr(self, "_mmaps", []):
            try:
                mm.close()
            except BufferError:
                pass
        self._mmaps = []

    def _load_weights(self):
        tensors: Dict[str, Tuple[str, Tuple[int, ...], memoryview]] = {}
        for file in sorted(self.model_path.glob("*.safetensors")):
            part, mm = _open_safetensors(file)
            self._mmaps.append(mm)
            tensors.update(part)

        w = self._weights

        def copy_to(c_tensor, name: str, reshape: Tuple[int, ...] | None = None):
            if c_tensor is None:
                raise RuntimeError(f"null destination tensor for {name}")
            if name not in tensors:
                raise KeyError(f"missing weight: {name}")
            dtype, shape, raw = tensors[name]
            np_dtype = _ST_TO_NUMPY[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
            if reshape is not None:
                arr = arr.reshape(reshape)
            # 强制拷贝，断开对 mmap 的导出引用
            arr = np.array(arr, dtype=np_dtype, order="C", copy=True)
            LIB_LLAISYS.tensorLoad(c_tensor, arr.ctypes.data_as(ctypes.c_void_p))

        copy_to(w.in_embed, "model.embed_tokens.weight")
        if "lm_head.weight" in tensors:
            copy_to(w.out_embed, "lm_head.weight")
        else:
            copy_to(w.out_embed, "model.embed_tokens.weight")
        copy_to(w.out_norm_w, "model.norm.weight")

        for l in range(self.meta.nlayer):
            prefix = f"model.layers.{l}"
            copy_to(w.attn_norm_w[l], f"{prefix}.input_layernorm.weight")
            copy_to(w.attn_q_w[l], f"{prefix}.self_attn.q_proj.weight")
            copy_to(w.attn_q_b[l], f"{prefix}.self_attn.q_proj.bias")
            copy_to(w.attn_k_w[l], f"{prefix}.self_attn.k_proj.weight")
            copy_to(w.attn_k_b[l], f"{prefix}.self_attn.k_proj.bias")
            copy_to(w.attn_v_w[l], f"{prefix}.self_attn.v_proj.weight")
            copy_to(w.attn_v_b[l], f"{prefix}.self_attn.v_proj.bias")
            copy_to(w.attn_o_w[l], f"{prefix}.self_attn.o_proj.weight")
            copy_to(w.mlp_norm_w[l], f"{prefix}.post_attention_layernorm.weight")
            copy_to(w.mlp_gate_w[l], f"{prefix}.mlp.gate_proj.weight")
            copy_to(w.mlp_up_w[l], f"{prefix}.mlp.up_proj.weight")
            copy_to(w.mlp_down_w[l], f"{prefix}.mlp.down_proj.weight")

        tensors.clear()

    def _infer(self, token_ids: Sequence[int]) -> int:
        arr = np.ascontiguousarray(token_ids, dtype=np.int64)
        return int(
            LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_size_t(arr.size),
            )
        )

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        # --test 使用 argmax；当前 C 后端固定 argmax
        _ = (top_k, top_p, temperature)
        if max_new_tokens is None:
            max_new_tokens = 128
        if max_new_tokens <= 0:
            return list(inputs)

        prompt = list(inputs)
        if not prompt:
            return []

        outputs = list(prompt)
        # Prefill：整段 prompt 一次推理，写入 KV-Cache
        next_token = self._infer(prompt)
        outputs.append(next_token)
        if next_token == self.meta.end_token:
            return outputs

        for _ in range(max_new_tokens - 1):
            next_token = self._infer([outputs[-1]])
            outputs.append(next_token)
            if next_token == self.meta.end_token:
                break
        return outputs

    def __del__(self):
        self._release_mmaps()
        if getattr(self, "_model", None):
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None
