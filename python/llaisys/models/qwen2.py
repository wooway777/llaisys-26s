from ctypes import byref, c_int, c_int64, c_size_t, c_void_p
import json
from pathlib import Path
from typing import Sequence

from safetensors import safe_open

from ..libllaisys import (
    DataType,
    DeviceType,
    LIB_LLAISYS,
    LlaisysQwen2Meta,
)


_DTYPES = {
    "float32": DataType.F32,
    "float16": DataType.F16,
    "bfloat16": DataType.BF16,
}


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self._model = None
        model_path = Path(model_path)
        with (model_path / "config.json").open("r", encoding="utf-8") as file:
            config = json.load(file)

        dtype_name = config.get("dtype", config.get("torch_dtype", "bfloat16"))
        if dtype_name not in _DTYPES:
            raise ValueError(f"Unsupported Qwen2 dtype: {dtype_name}")

        hidden_size = int(config["hidden_size"])
        nhead = int(config["num_attention_heads"])
        if hidden_size % nhead:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        eos_token = config["eos_token_id"]
        if isinstance(eos_token, list):
            eos_token = eos_token[0]

        self._meta = LlaisysQwen2Meta(
            int(_DTYPES[dtype_name]),
            int(config["num_hidden_layers"]),
            hidden_size,
            nhead,
            int(config["num_key_value_heads"]),
            hidden_size // nhead,
            int(config["intermediate_size"]),
            int(config["max_position_embeddings"]),
            int(config["vocab_size"]),
            float(config.get("rms_norm_eps", 1e-6)),
            float(config.get("rope_theta", 10000.0)),
            int(eos_token),
        )
        device_id = c_int(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self._meta), int(device), byref(device_id), 1
        )
        if not self._model:
            raise RuntimeError("Failed to create the LLAISYS Qwen2 model")

        try:
            self._load_weights(model_path)
        except Exception:
            self.close()
            raise

    def _load_weights(self, model_path: Path):
        for file in sorted(model_path.glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as tensors:
                for name in tensors.keys():
                    tensor = tensors.get_tensor(name).contiguous()
                    loaded = LIB_LLAISYS.llaisysQwen2ModelLoadWeight(
                        self._model,
                        name.encode("utf-8"),
                        c_void_p(tensor.data_ptr()),
                        c_size_t(tensor.numel() * tensor.element_size()),
                    )
                    if not loaded:
                        raise ValueError(f"Failed to load Qwen2 weight: {name}")

        loaded = int(
            LIB_LLAISYS.llaisysQwen2ModelLoadedWeightCount(self._model)
        )
        expected = int(
            LIB_LLAISYS.llaisysQwen2ModelExpectedWeightCount(self._model)
        )
        if loaded != expected:
            raise ValueError(
                f"Incomplete Qwen2 checkpoint: loaded {loaded} of {expected} weights"
            )

    def close(self):
        if self._model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

    def __del__(self):
        self.close()

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        del top_k, top_p, temperature
        if self._model is None:
            raise RuntimeError("Qwen2 model has been closed")
        if not inputs:
            raise ValueError("Qwen2 generation requires at least one input token")
        if max_new_tokens is None:
            max_new_tokens = 128
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")

        output = [int(token) for token in inputs]
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)
        pending = output
        for _ in range(max_new_tokens):
            token_buffer = (c_int64 * len(pending))(*pending)
            next_token = int(
                LIB_LLAISYS.llaisysQwen2ModelInfer(
                    self._model, token_buffer, len(pending)
                )
            )
            if next_token < 0:
                raise RuntimeError("LLAISYS Qwen2 inference failed")
            output.append(next_token)
            if next_token == self._meta.end_token:
                break
            pending = [next_token]
        return output
