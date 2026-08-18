from typing import Sequence

from ..libllaisys import LIB_LLAISYS, DeviceType, DataType
from ..libllaisys import LlaisysQwen2Meta

from ctypes import byref, c_int, c_int64, c_size_t, c_void_p
from pathlib import Path
import ctypes
import gc
import json

import safetensors


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self.model_path = Path(model_path)
        self.device = DeviceType(device)
        self.device_id = 0

        config = self._load_config(self.model_path)
        self.meta = self._make_meta(config)

        self._trim_host_memory()
        device_ids = (c_int * 1)(self.device_id)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self.meta),
            self.device,
            device_ids,
            c_int(1),
        )
        if not self._model:
            raise RuntimeError("Failed to create Qwen2 model")

        self.weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents
        self._load_weights()
        self._trim_host_memory()

    @staticmethod
    def _trim_host_memory():
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def __del__(self):
        if hasattr(self, "_model") and self._model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

    @staticmethod
    def _load_config(model_path: Path) -> dict:
        config_path = model_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"config.json not found under {model_path}")
        return json.loads(config_path.read_text())

    @staticmethod
    def _torch_dtype_to_llaisys(dtype) -> DataType:
        import torch

        if dtype == torch.bfloat16:
            return DataType.BF16
        if dtype == torch.float16:
            return DataType.F16
        if dtype == torch.float32:
            return DataType.F32
        raise TypeError(f"Unsupported model dtype: {dtype}")

    def _make_meta(self, config: dict) -> LlaisysQwen2Meta:
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        head_dim = int(config.get("head_dim", hidden_size // num_heads))
        eos_token_id = config.get("eos_token_id")
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]

        dtype_name = str(config.get("torch_dtype", "bfloat16"))
        if dtype_name in ("bfloat16", "torch.bfloat16"):
            dtype = DataType.BF16
        elif dtype_name in ("float16", "torch.float16"):
            dtype = DataType.F16
        elif dtype_name in ("float32", "torch.float32"):
            dtype = DataType.F32
        else:
            raise TypeError(f"Unsupported config torch_dtype: {dtype_name}")

        return LlaisysQwen2Meta(
            dtype,
            int(config["num_hidden_layers"]),
            hidden_size,
            num_heads,
            int(config["num_key_value_heads"]),
            head_dim,
            int(config["intermediate_size"]),
            int(config["max_position_embeddings"]),
            int(config["vocab_size"]),
            float(config["rms_norm_eps"]),
            float(config.get("rope_theta", 10000.0)),
            int(eos_token_id),
        )

    @staticmethod
    def _tensor_shape(tensor_handle) -> tuple[int, ...]:
        ndim = int(LIB_LLAISYS.tensorGetNdim(tensor_handle))
        shape = (c_size_t * ndim)()
        LIB_LLAISYS.tensorGetShape(tensor_handle, shape)
        return tuple(int(shape[i]) for i in range(ndim))

    def _weight_targets(self) -> dict[str, object]:
        targets = {
            "model.embed_tokens.weight": self.weights.in_embed,
            "lm_head.weight": self.weights.out_embed,
            "model.norm.weight": self.weights.out_norm_w,
        }
        for layer in range(self.meta.nlayer):
            prefix = f"model.layers.{layer}"
            targets[f"{prefix}.input_layernorm.weight"] = self.weights.attn_norm_w[layer]
            targets[f"{prefix}.self_attn.q_proj.weight"] = self.weights.attn_q_w[layer]
            targets[f"{prefix}.self_attn.q_proj.bias"] = self.weights.attn_q_b[layer]
            targets[f"{prefix}.self_attn.k_proj.weight"] = self.weights.attn_k_w[layer]
            targets[f"{prefix}.self_attn.k_proj.bias"] = self.weights.attn_k_b[layer]
            targets[f"{prefix}.self_attn.v_proj.weight"] = self.weights.attn_v_w[layer]
            targets[f"{prefix}.self_attn.v_proj.bias"] = self.weights.attn_v_b[layer]
            targets[f"{prefix}.self_attn.o_proj.weight"] = self.weights.attn_o_w[layer]
            targets[f"{prefix}.post_attention_layernorm.weight"] = self.weights.mlp_norm_w[layer]
            targets[f"{prefix}.mlp.gate_proj.weight"] = self.weights.mlp_gate_w[layer]
            targets[f"{prefix}.mlp.up_proj.weight"] = self.weights.mlp_up_w[layer]
            targets[f"{prefix}.mlp.down_proj.weight"] = self.weights.mlp_down_w[layer]
        return targets

    def _load_weights(self):
        targets = self._weight_targets()
        loaded = set()

        files = sorted(self.model_path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found under {self.model_path}")

        for file in files:
            with safetensors.safe_open(file, framework="pt", device="cpu") as data:
                for name in data.keys():
                    if name not in targets:
                        continue
                    tensor = data.get_tensor(name).contiguous()
                    if self._torch_dtype_to_llaisys(tensor.dtype) != DataType(self.meta.dtype):
                        raise TypeError(f"Unexpected dtype for {name}: {tensor.dtype}")
                    expected_shape = self._tensor_shape(targets[name])
                    if tuple(tensor.shape) != expected_shape:
                        raise ValueError(
                            f"Shape mismatch for {name}: checkpoint {tuple(tensor.shape)}, backend {expected_shape}"
                        )
                    LIB_LLAISYS.tensorLoad(targets[name], c_void_p(tensor.data_ptr()))
                    loaded.add(name)

        missing = sorted(set(targets) - loaded)
        if missing:
            preview = ", ".join(missing[:8])
            raise RuntimeError(f"Missing {len(missing)} Qwen2 weights, e.g. {preview}")

    def reset(self):
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

    def _infer(self, token_ids: Sequence[int]) -> int:
        if len(token_ids) == 0:
            raise ValueError("Qwen2 inference needs at least one token")
        token_buf = (c_int64 * len(token_ids))(*[int(x) for x in token_ids])
        return int(
            LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model,
                token_buf,
                c_size_t(len(token_ids)),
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
        if max_new_tokens is None:
            max_new_tokens = 128
        self.reset()
        outputs = [int(x) for x in inputs]
        step_tokens = outputs
        for _ in range(max_new_tokens):
            next_token = self._infer(step_tokens)
            outputs.append(next_token)
            if next_token == int(self.meta.end_token):
                break
            step_tokens = [next_token]
        return outputs
