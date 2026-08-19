from typing import Sequence
import json
import ctypes
import numpy as np
import ml_dtypes
from ..libllaisys import (
    LIB_LLAISYS, LlaisysQwen2Meta, LlaisysQwen2Weights, DeviceType, DataType,
    llaisysDeviceType_t,
)

from pathlib import Path
import safetensors

layer_mapping = {
    "input_layernorm.weight":           "attn_norm_w",
    "post_attention_layernorm.weight":  "mlp_norm_w",
    "self_attn.q_proj.weight":          "attn_q_w",
    "self_attn.q_proj.bias":            "attn_q_b",
    "self_attn.k_proj.weight":          "attn_k_w",
    "self_attn.k_proj.bias":            "attn_k_b",
    "self_attn.v_proj.weight":          "attn_v_w",
    "self_attn.v_proj.bias":            "attn_v_b",
    "self_attn.o_proj.weight":          "attn_o_w",
    "mlp.gate_proj.weight":             "mlp_gate_w",
    "mlp.up_proj.weight":               "mlp_up_w",
    "mlp.down_proj.weight":             "mlp_down_w",
}

scalar_mapping = {
    "model.embed_tokens.weight": "in_embed",
    "model.norm.weight":         "out_norm_w",
    "lm_head.weight":            "out_embed",
}

class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)
        with open(model_path / "config.json") as f:
            cfg = json.load(f)
        meta = LlaisysQwen2Meta()
        meta.dtype = DataType.BF16
        meta.nlayer = cfg["num_hidden_layers"]
        meta.hs = cfg["hidden_size"]
        meta.nh = cfg["num_attention_heads"]
        meta.nkvh = cfg["num_key_value_heads"]
        meta.dh = cfg["hidden_size"] // cfg["num_attention_heads"]
        meta.di = cfg["intermediate_size"]
        meta.maxseq = cfg["max_position_embeddings"]
        meta.voc = cfg["vocab_size"]
        meta.epsilon = cfg["rms_norm_eps"]
        meta.theta = cfg["rope_theta"]
        meta.end_token = cfg["eos_token_id"]
        
        device_ids = (ctypes.c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(meta), device, device_ids, 1)
        self._weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents
        self._meta = meta
        
        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="numpy", device="cpu")
            for name_ in data_.keys():

                parts = name_.split(".")
                if parts[1] == "layers" :
                    suffix = ".".join(parts[3:])
                    field = layer_mapping[suffix]
                    handle = getattr(self._weights, field)[int(parts[2])]
                else:
                    field = scalar_mapping[name_]
                    handle = getattr(self._weights, field)
                
                arr = data_.get_tensor(name_)
                arr = np.ascontiguousarray(arr)
                LIB_LLAISYS.tensorLoad(handle, arr.ctypes.data)
                    
                    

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
        tokens = list(inputs)
        while len(tokens) - len(inputs) < max_new_tokens:
            arr = (ctypes.c_int64 * len(tokens))(*tokens)
            nxt = LIB_LLAISYS.llaisysQwen2ModelInfer(self._model, arr, len(tokens))
            tokens.append(int(nxt))
            if nxt == self._meta.end_token:
                break
        return tokens
