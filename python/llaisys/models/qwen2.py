from typing import Sequence
from ctypes import byref, c_int, c_int64, c_void_p

from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType, DataType, LlaisysQwen2Meta

from pathlib import Path
import json
import safetensors


def _dtype_from_config(torch_dtype: str) -> DataType:
    if torch_dtype == "bfloat16":
        return DataType.BF16
    if torch_dtype == "float16":
        return DataType.F16
    if torch_dtype == "float32":
        return DataType.F32
    raise ValueError(f"Unsupported Qwen2 dtype: {torch_dtype}")


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self.model_path = Path(model_path)
        self.device = device
        self.model = None

        config_path = self.model_path / "config.json"
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        self.dtype = _dtype_from_config(config["torch_dtype"])
        self.nlayer = config["num_hidden_layers"]
        self.hs = config["hidden_size"]
        self.nh = config["num_attention_heads"]
        self.nkvh = config["num_key_value_heads"]
        self.dh = self.hs // self.nh
        self.di = config["intermediate_size"]
        self.maxseq = config["max_position_embeddings"]
        self.voc = config["vocab_size"]
        self.epsilon = config["rms_norm_eps"]
        self.theta = config["rope_theta"]
        self.end_token = config["eos_token_id"]

        self.meta = LlaisysQwen2Meta(
            self.dtype,
            self.nlayer,
            self.hs,
            self.nh,
            self.nkvh,
            self.dh,
            self.di,
            self.maxseq,
            self.voc,
            self.epsilon,
            self.theta,
            self.end_token,
        )

        device_ids = (c_int * 1)(0)
        self.model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self.meta),
            int(self.device),
            device_ids,
            1,
        )
        if not self.model:
            raise RuntimeError("Failed to create LLAISYS Qwen2 model")

        self.weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self.model).contents

        print("Loaded Qwen2 config:")
        print(f"  dtype={self.dtype.name}")
        print(f"  nlayer={self.nlayer}, hs={self.hs}, nh={self.nh}, nkvh={self.nkvh}, dh={self.dh}")
        print(f"  di={self.di}, voc={self.voc}, maxseq={self.maxseq}")
        print(f"  eps={self.epsilon}, theta={self.theta}, eos={self.end_token}")

        self._load_weights()

    def __del__(self):
        if hasattr(self, "model") and self.model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self.model)
            self.model = None

    def _load_tensor(self, handle, tensor, name: str):
        tensor = tensor.contiguous()
        LIB_LLAISYS.tensorLoad(handle, c_void_p(tensor.data_ptr()))

    def _weight_handle(self, name: str):
        if name == "model.embed_tokens.weight":
            return self.weights.in_embed

        if name == "lm_head.weight":
            return self.weights.out_embed

        if name == "model.norm.weight":
            return self.weights.out_norm_w

        prefix = "model.layers."
        if not name.startswith(prefix):
            raise KeyError(f"Unknown Qwen2 weight: {name}")

        rest = name[len(prefix):]
        layer_str, suffix = rest.split(".", 1)
        layer = int(layer_str)

        if suffix == "input_layernorm.weight":
            return self.weights.attn_norm_w[layer]
        if suffix == "self_attn.q_proj.weight":
            return self.weights.attn_q_w[layer]
        if suffix == "self_attn.q_proj.bias":
            return self.weights.attn_q_b[layer]
        if suffix == "self_attn.k_proj.weight":
            return self.weights.attn_k_w[layer]
        if suffix == "self_attn.k_proj.bias":
            return self.weights.attn_k_b[layer]
        if suffix == "self_attn.v_proj.weight":
            return self.weights.attn_v_w[layer]
        if suffix == "self_attn.v_proj.bias":
            return self.weights.attn_v_b[layer]
        if suffix == "self_attn.o_proj.weight":
            return self.weights.attn_o_w[layer]
        if suffix == "post_attention_layernorm.weight":
            return self.weights.mlp_norm_w[layer]
        if suffix == "mlp.gate_proj.weight":
            return self.weights.mlp_gate_w[layer]
        if suffix == "mlp.up_proj.weight":
            return self.weights.mlp_up_w[layer]
        if suffix == "mlp.down_proj.weight":
            return self.weights.mlp_down_w[layer]

        raise KeyError(f"Unknown Qwen2 layer weight: {name}")

    def _load_weights(self):
        loaded = 0

        for file in sorted(self.model_path.glob("*.safetensors")):
            data = safetensors.safe_open(file, framework="pt", device="cpu")
            keys = list(data.keys())
            print(f"Loading weight file: {file.name}, tensors={len(keys)}")

            for name in keys:
                tensor = data.get_tensor(name)
                handle = self._weight_handle(name)
                self._load_tensor(handle, tensor, name)
                loaded += 1

        print(f"Loaded {loaded} Qwen2 tensors into LLAISYS backend")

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

        if top_k != 1:
            raise NotImplementedError("Qwen2.generate currently supports argmax sampling only")

        outputs = list(inputs)
        for _ in range(max_new_tokens):
            token_buf = (c_int64 * len(outputs))(*outputs)
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self.model,
                token_buf,
                len(outputs),
            )
            next_token = int(next_token)
            outputs.append(next_token)

            if next_token == self.end_token:
                break

        return outputs
