from typing import Sequence
from pathlib import Path

import ctypes
import json

import numpy as np
import safetensors
# Register the `bfloat16` dtype so safetensors can materialise BF16 weights
# as numpy arrays (the safetensors numpy backend does not import it itself).
import ml_dtypes  # noqa: F401

from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType, DataType
from ..libllaisys.qwen2 import LlaisysQwen2Meta


class Qwen2:
    """A Qwen2 / Qwen2.5 causal LM running on the LLAISYS backend.

    All the inference math lives in the C/C++ backend (`src/models/qwen2`).
    This wrapper only parses the model directory, feeds the safetensors
    weights into the backend through the C tensor API and drives the
    (KV-cached) token generation loop.
    """

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)

        with open(model_path / "config.json") as f:
            config = json.load(f)

        meta = LlaisysQwen2Meta(
            dtype=ctypes.c_int(DataType.BF16),
            nlayer=ctypes.c_size_t(config["num_hidden_layers"]),
            hs=ctypes.c_size_t(config["hidden_size"]),
            nh=ctypes.c_size_t(config["num_attention_heads"]),
            nkvh=ctypes.c_size_t(config["num_key_value_heads"]),
            dh=ctypes.c_size_t(config["hidden_size"] // config["num_attention_heads"]),
            di=ctypes.c_size_t(config["intermediate_size"]),
            maxseq=ctypes.c_size_t(config["max_position_embeddings"]),
            voc=ctypes.c_size_t(config["vocab_size"]),
            epsilon=ctypes.c_float(config["rms_norm_eps"]),
            theta=ctypes.c_float(config.get("rope_theta", 10000.0)),
            end_token=ctypes.c_int64(config.get("eos_token_id", 151643)),
        )

        device_id = 0
        device_ids = (ctypes.c_int * 1)(device_id)
        self._device = device
        self._end_token = int(config.get("eos_token_id", 151643))

        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(meta), ctypes.c_int(int(device)), device_ids, 1
        )
        weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents

        # Name suffix -> per-layer handle array.
        layer_handles = {
            "input_layernorm.weight": weights.attn_norm_w,
            "self_attn.q_proj.weight": weights.attn_q_w,
            "self_attn.q_proj.bias": weights.attn_q_b,
            "self_attn.k_proj.weight": weights.attn_k_w,
            "self_attn.k_proj.bias": weights.attn_k_b,
            "self_attn.v_proj.weight": weights.attn_v_w,
            "self_attn.v_proj.bias": weights.attn_v_b,
            "self_attn.o_proj.weight": weights.attn_o_w,
            "post_attention_layernorm.weight": weights.mlp_norm_w,
            "mlp.gate_proj.weight": weights.mlp_gate_w,
            "mlp.up_proj.weight": weights.mlp_up_w,
            "mlp.down_proj.weight": weights.mlp_down_w,
        }

        out_embed_loaded = False
        for file in sorted(model_path.glob("*.safetensors")):
            with safetensors.safe_open(file, framework="numpy", device="cpu") as f:
                for name in f.keys():
                    handles = self._resolve_handles(name, weights, layer_handles, config)
                    if not handles:
                        continue
                    arr = f.get_tensor(name)
                    # Weights are BF16; make sure the host buffer is contiguous
                    # so `tensorLoad` can copy it straight into the tensor.
                    arr = np.ascontiguousarray(arr)
                    for handle in handles:
                        LIB_LLAISYS.tensorLoad(handle, arr.ctypes.data)
                    if name == "lm_head.weight":
                        out_embed_loaded = True

        if not out_embed_loaded:
            # Tied lm_head / embedding: point lm_head at the embedding matrix.
            LIB_LLAISYS.tensorLoad(
                weights.out_embed, LIB_LLAISYS.tensorGetData(weights.in_embed)
            )

    def _resolve_handles(self, name, weights, layer_handles, config):
        if name == "model.embed_tokens.weight":
            if config.get("tie_word_embeddings"):
                # Shared lm_head / embedding matrix.
                return (weights.in_embed, weights.out_embed)
            return (weights.in_embed,)
        if name == "lm_head.weight":
            return (weights.out_embed,)
        if name == "model.norm.weight":
            return (weights.out_norm_w,)

        parts = name.split(".")
        if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers":
            layer = int(parts[2])
            suffix = ".".join(parts[3:])
            if suffix in layer_handles:
                return (layer_handles[suffix][layer],)
        return ()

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

        # Start a fresh generation (discard any previous KV cache).
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

        # Prefill the whole prompt, then decode one token at a time.
        # The backend maintains the KV cache, so the prompt is only
        # processed once.
        input_arr = (ctypes.c_int64 * len(inputs))(*inputs)
        next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
            self._model, input_arr, len(inputs)
        )
        tokens = list(inputs) + [next_token]

        single = (ctypes.c_int64 * 1)(0)
        while len(tokens) - len(inputs) < max_new_tokens:
            if next_token == self._end_token:
                break
            single[0] = next_token
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(self._model, single, 1)
            tokens.append(next_token)

        return tokens
