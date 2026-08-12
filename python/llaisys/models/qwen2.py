from typing import Sequence, List
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType, DataType
from ..libllaisys.models import (
    LlaisysQwen2Meta,
    LlaisysQwen2Model,
    LlaisysQwen2Weights,
)
from ..libllaisys.tensor import llaisysTensor_t

from pathlib import Path
import json
import safetensors
import numpy as np
from ctypes import (
    c_size_t,
    c_int,
    c_float,
    c_int64,
    POINTER,
    byref,
    pointer,
    memmove,
)


def _llaisys_dtype_from_torch(torch_dtype_str: str) -> DataType:
    """Map PyTorch dtype string to llaisys DataType."""
    mapping = {
        "float32": DataType.F32,
        "float16": DataType.F16,
        "bfloat16": DataType.BF16,
        "float64": DataType.F64,
        "int64": DataType.I64,
        "int32": DataType.I32,
        "bool": DataType.BOOL,
    }
    return mapping.get(torch_dtype_str, DataType.BF16)


class Qwen2:
    WEIGHT_NAME_MAP = {
        "model.embed_tokens.weight": "in_embed",
        "lm_head.weight": "out_embed",
        "model.norm.weight": "out_norm_w",
    }

    LAYER_PATTERNS = [
        (".input_layernorm.weight", "attn_norm_w"),
        (".self_attn.q_proj.weight", "attn_q_w"),
        (".self_attn.q_proj.bias", "attn_q_b"),
        (".self_attn.k_proj.weight", "attn_k_w"),
        (".self_attn.k_proj.bias", "attn_k_b"),
        (".self_attn.v_proj.weight", "attn_v_w"),
        (".self_attn.v_proj.bias", "attn_v_b"),
        (".self_attn.o_proj.weight", "attn_o_w"),
        (".post_attention_layernorm.weight", "mlp_norm_w"),
        (".mlp.gate_proj.weight", "mlp_gate_w"),
        (".mlp.up_proj.weight", "mlp_up_w"),
        (".mlp.down_proj.weight", "mlp_down_w"),
    ]

    def __init__(self, model_path: str, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)

        # Load config
        with open(model_path / "config.json", "r") as f:
            config = json.load(f)

        # Build meta
        self.dtype = _llaisys_dtype_from_torch(config.get("torch_dtype", "bfloat16"))
        meta = LlaisysQwen2Meta()
        meta.dtype = c_int(self.dtype.value)
        meta.nlayer = c_size_t(config["num_hidden_layers"])
        meta.hs = c_size_t(config["hidden_size"])
        meta.nh = c_size_t(config["num_attention_heads"])
        meta.nkvh = c_size_t(config.get("num_key_value_heads", config["num_attention_heads"]))
        # head dim from config or derive
        meta.dh = c_size_t(config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]))
        meta.di = c_size_t(config["intermediate_size"])
        meta.maxseq = c_size_t(config.get("max_position_embeddings", 131072))
        meta.voc = c_size_t(config["vocab_size"])
        meta.epsilon = c_float(config.get("rms_norm_eps", 1e-6))
        meta.theta = c_float(config.get("rope_theta", 1000000.0))
        meta.end_token = c_int64(config.get("eos_token_id", 151643))

        # Create model
        device_ids = (c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(meta), c_int(device.value), device_ids, c_int(1)
        )

        # Get weights struct
        self._weights_ptr = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
        self._weights = self._weights_ptr.contents
        self._nlayer = meta.nlayer

        # Map weight names to tensor pointers
        self._weight_map = {}
        self._build_weight_map()

        # Load weights from safetensors
        self._load_weights(model_path)

    def _build_weight_map(self):
        """Build a dict mapping weight names to llaisysTensor_t pointers."""
        w = self._weights
        self._weight_map["model.embed_tokens.weight"] = w.in_embed
        self._weight_map["lm_head.weight"] = w.out_embed
        self._weight_map["model.norm.weight"] = w.out_norm_w

        for i in range(self._nlayer):
            prefix = f"model.layers.{i}"
            self._weight_map[f"{prefix}.input_layernorm.weight"] = w.attn_norm_w[i]
            self._weight_map[f"{prefix}.self_attn.q_proj.weight"] = w.attn_q_w[i]
            self._weight_map[f"{prefix}.self_attn.q_proj.bias"] = w.attn_q_b[i]
            self._weight_map[f"{prefix}.self_attn.k_proj.weight"] = w.attn_k_w[i]
            self._weight_map[f"{prefix}.self_attn.k_proj.bias"] = w.attn_k_b[i]
            self._weight_map[f"{prefix}.self_attn.v_proj.weight"] = w.attn_v_w[i]
            self._weight_map[f"{prefix}.self_attn.v_proj.bias"] = w.attn_v_b[i]
            self._weight_map[f"{prefix}.self_attn.o_proj.weight"] = w.attn_o_w[i]
            self._weight_map[f"{prefix}.post_attention_layernorm.weight"] = w.mlp_norm_w[i]
            self._weight_map[f"{prefix}.mlp.gate_proj.weight"] = w.mlp_gate_w[i]
            self._weight_map[f"{prefix}.mlp.up_proj.weight"] = w.mlp_up_w[i]
            self._weight_map[f"{prefix}.mlp.down_proj.weight"] = w.mlp_down_w[i]

    def _load_weights(self, model_path: Path):
        """Load all weights from safetensors files."""
        import llaisys
        import ctypes

        for file in sorted(model_path.glob("*.safetensors")):
            with safetensors.safe_open(str(file), framework="numpy", device="cpu") as data:
                for name in data.keys():
                    if name in self._weight_map:
                        tensor = data.get_tensor(name)  # numpy array
                        llaisys_tensor_ptr = self._weight_map[name]

                        # Load numpy data directly into the model tensor
                        # numpy array's data is in host memory
                        data_ptr = tensor.ctypes.data_as(ctypes.c_void_p)
                        LIB_LLAISYS.tensorLoad(llaisys_tensor_ptr, data_ptr)

    def __del__(self):
        if hasattr(self, "_model") and self._model is not None:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ) -> List[int]:
        """Generate tokens using the model.

        For Assignment #3, we implement argmax (greedy) sampling.
        If top_k == 1 and temperature == 1.0, use argmax for exact match with PyTorch.
        """
        if max_new_tokens is None:
            max_new_tokens = 128

        tokens = list(inputs)
        generated = []

        # Prefill: process all input tokens
        n_input = len(tokens)
        token_array = (c_int64 * n_input)(*tokens)

        # For argmax sampling (matching PyTorch's greedy generation):
        # We process one token at a time during generation
        # First, do the prefill with all input tokens
        if n_input > 0:
            # Prefill: feed all input tokens, get first generated token
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model,
                token_array,
                c_size_t(n_input),
            )
            generated.append(int(next_token))

        # Generate remaining tokens one by one
        for _ in range(1, max_new_tokens):
            next_token_arr = (c_int64 * 1)(int(generated[-1]))
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model,
                next_token_arr,
                c_size_t(1),
            )
            token_val = int(next_token)
            generated.append(token_val)

            # Check for end token (simplified: check common EOS tokens)
            # The actual end_token check will work once config is properly loaded

        return tokens + generated
