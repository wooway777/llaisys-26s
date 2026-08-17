from typing import Sequence
import ctypes
import json
from pathlib import Path

import safetensors
import torch

from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType
from ..libllaisys import DataType
from ..libllaisys.qwen2 import LlaisysQwen2Meta
from ..libllaisys.qwen2 import LlaisysQwen2Weights
from ..libllaisys.tensor import llaisysTensor_t
from ..tensor import Tensor

_TORCH_DTYPE_TO_LLAISYS = {
    "bfloat16": DataType.BF16,
    "float16": DataType.F16,
    "float32": DataType.F32,
}


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)
        self._model_path = model_path
        self._device = device
        self._config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        self._dtype = _TORCH_DTYPE_TO_LLAISYS[self._config.get("torch_dtype", "bfloat16")]
        self.end_token = int(self._config.get("eos_token_id", -1))

        hidden_size = int(self._config["hidden_size"])
        num_layers = int(self._config["num_hidden_layers"])
        num_heads = int(self._config["num_attention_heads"])
        num_kv_heads = int(self._config["num_key_value_heads"])
        head_dim = hidden_size // num_heads
        intermediate_size = int(self._config["intermediate_size"])
        vocab_size = int(self._config["vocab_size"])

        self._meta = LlaisysQwen2Meta()
        self._meta.dtype = int(self._dtype)
        self._meta.nlayer = num_layers
        self._meta.hs = hidden_size
        self._meta.nh = num_heads
        self._meta.nkvh = num_kv_heads
        self._meta.dh = head_dim
        self._meta.di = intermediate_size
        self._meta.maxseq = min(
            int(self._config.get("max_position_embeddings", 4096)),
            int(self._config.get("sliding_window", 4096)),
        )
        self._meta.voc = vocab_size
        self._meta.epsilon = float(self._config["rms_norm_eps"])
        self._meta.theta = float(self._config.get("rope_theta", 10000.0))
        self._meta.end_token = self.end_token

        device_ids = (ctypes.c_int * 1)(0) if device != DeviceType.CPU else None
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(self._meta),
            int(device),
            device_ids,
            1 if device_ids is not None else 0,
        )
        self._tensors = {}
        self._arrays = {}

        self._load_weights()
        weights = self._build_weight_struct()
        LIB_LLAISYS.llaisysQwen2ModelSetWeights(self._model, ctypes.byref(weights))

    def _load_weights(self):
        wanted = set()
        wanted.add("model.embed_tokens.weight")
        wanted.add("model.norm.weight")
        wanted.add("lm_head.weight")
        for layer in range(int(self._config["num_hidden_layers"])):
            prefix = f"model.layers.{layer}."
            wanted.update(
                {
                    f"{prefix}input_layernorm.weight",
                    f"{prefix}self_attn.q_proj.weight",
                    f"{prefix}self_attn.q_proj.bias",
                    f"{prefix}self_attn.k_proj.weight",
                    f"{prefix}self_attn.k_proj.bias",
                    f"{prefix}self_attn.v_proj.weight",
                    f"{prefix}self_attn.v_proj.bias",
                    f"{prefix}self_attn.o_proj.weight",
                    f"{prefix}post_attention_layernorm.weight",
                    f"{prefix}mlp.gate_proj.weight",
                    f"{prefix}mlp.up_proj.weight",
                    f"{prefix}mlp.down_proj.weight",
                }
            )

        for file in sorted(self._model_path.glob("*.safetensors")):
            with safetensors.safe_open(file, framework="pt") as data_:
                for name_ in data_.keys():
                    if name_ not in wanted:
                        continue
                    tensor = data_.get_tensor(name_)
                    if self._dtype in (DataType.BF16, DataType.F16):
                        raw = (
                            tensor.detach()
                            .reshape(-1)
                            .view(torch.uint16)
                            .cpu()
                            .numpy()
                            .tobytes()
                        )
                    else:
                        raw = tensor.detach().cpu().numpy().tobytes()
                    llaisys_tensor = Tensor(
                        tuple(tensor.shape),
                        dtype=self._dtype,
                        device=self._device,
                    )
                    llaisys_tensor.load(ctypes.c_char_p(raw))
                    self._tensors[name_] = llaisys_tensor

    def _build_weight_struct(self):
        weights = LlaisysQwen2Weights()
        weights.in_embed = self._tensors["model.embed_tokens.weight"].lib_tensor()
        weights.out_embed = self._tensors["lm_head.weight"].lib_tensor()
        weights.out_norm_w = self._tensors["model.norm.weight"].lib_tensor()

        num_layers = int(self._config["num_hidden_layers"])
        arrays = {
            "attn_norm_w": [
                self._tensors[f"model.layers.{layer}.input_layernorm.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_q_w": [
                self._tensors[f"model.layers.{layer}.self_attn.q_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_q_b": [
                self._tensors[f"model.layers.{layer}.self_attn.q_proj.bias"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_k_w": [
                self._tensors[f"model.layers.{layer}.self_attn.k_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_k_b": [
                self._tensors[f"model.layers.{layer}.self_attn.k_proj.bias"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_v_w": [
                self._tensors[f"model.layers.{layer}.self_attn.v_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_v_b": [
                self._tensors[f"model.layers.{layer}.self_attn.v_proj.bias"].lib_tensor()
                for layer in range(num_layers)
            ],
            "attn_o_w": [
                self._tensors[f"model.layers.{layer}.self_attn.o_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "mlp_norm_w": [
                self._tensors[
                    f"model.layers.{layer}.post_attention_layernorm.weight"
                ].lib_tensor()
                for layer in range(num_layers)
            ],
            "mlp_gate_w": [
                self._tensors[f"model.layers.{layer}.mlp.gate_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "mlp_up_w": [
                self._tensors[f"model.layers.{layer}.mlp.up_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
            "mlp_down_w": [
                self._tensors[f"model.layers.{layer}.mlp.down_proj.weight"].lib_tensor()
                for layer in range(num_layers)
            ],
        }

        for key, values in arrays.items():
            array = (llaisysTensor_t * num_layers)(*values)
            self._arrays[key] = array
            setattr(weights, key, ctypes.cast(array, ctypes.POINTER(llaisysTensor_t)))

        return weights

    def __del__(self):
        if getattr(self, "_model", None) is not None:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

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
        tokens = [int(token) for token in inputs]
        if not tokens or max_new_tokens <= 0:
            return tokens

        for _ in range(int(max_new_tokens)):
            input_array = (ctypes.c_int64 * len(tokens))(*tokens)
            next_token = int(
                LIB_LLAISYS.llaisysQwen2ModelInfer(
                    self._model,
                    input_array,
                    len(tokens),
                )
            )
            tokens.append(next_token)
            if next_token == self.end_token:
                break

        return tokens
