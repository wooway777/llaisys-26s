import ctypes
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import safetensors

try:
    import ml_dtypes  # noqa: F401  (registers bfloat16 with numpy)
except Exception:
    pass

from ..libllaisys import (
    LIB_LLAISYS,
    DeviceType,
    DataType,
    llaisysDataType_t,
    llaisysDeviceType_t,
    llaisysTensor_t,
    LlaisysQwen2Meta,
)
from ..tensor import Tensor


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)
        with open(model_path / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        hidden = int(config["hidden_size"])
        nlayer = int(config["num_hidden_layers"])
        nh = int(config["num_attention_heads"])
        nkvh = int(config["num_key_value_heads"])
        dh = hidden // nh
        di = int(config["intermediate_size"])
        maxseq = int(config.get("max_position_embeddings", 2048))
        voc = int(config["vocab_size"])
        eps = float(config.get("rms_norm_eps", 1e-6))
        theta = float(config.get("rope_theta", 10000.0))

        eos = config.get("eos_token_id", 0)
        if isinstance(eos, (list, tuple)):
            eos_ids = {int(x) for x in eos}
            end_token = sorted(eos_ids)[0]
        else:
            eos_ids = {int(eos)}
            end_token = int(eos)

        dtype = DataType.BF16

        meta = LlaisysQwen2Meta()
        meta.dtype = llaisysDataType_t(dtype)
        meta.nlayer = nlayer
        meta.hs = hidden
        meta.nh = nh
        meta.nkvh = nkvh
        meta.dh = dh
        meta.di = di
        meta.maxseq = maxseq
        meta.voc = voc
        meta.epsilon = eps
        meta.theta = theta
        meta.end_token = end_token

        device_ids = (ctypes.c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(meta),
            llaisysDeviceType_t(device),
            device_ids,
            1,
        )
        if not self._model:
            raise RuntimeError("llaisysQwen2ModelCreate failed")

        self._eos_ids = eos_ids
        self._device = device
        self._tensors = []       # keep llaisys.Tensor objects alive
        self._layer_arrays = []  # keep ctypes pointer arrays alive

        # Open safetensors shards (lazy per-tensor access).
        shards = sorted(model_path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files in {model_path}")
        self._shards = [
            safetensors.safe_open(str(p), framework="numpy", device="cpu")
            for p in shards
        ]
        self._name_to_shard = {}
        for shard in self._shards:
            for name in shard.keys():
                self._name_to_shard[name] = shard

        weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents

        def make_tensor(shape):
            t = Tensor(shape=tuple(shape), dtype=dtype, device=device, device_id=0)
            self._tensors.append(t)
            return t

        def load_weight(name, t):
            if name not in self._name_to_shard:
                raise KeyError(f"weight {name} not found in safetensors")
            arr = self._name_to_shard[name].get_tensor(name)
            arr = np.ascontiguousarray(arr)
            expected = tuple(t.shape())
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f"shape mismatch for {name}: "
                    f"safetensors {tuple(arr.shape)} vs expected {expected}"
                )
            t.load(ctypes.c_void_p(arr.ctypes.data))

        def make_layer_array():
            arr = (llaisysTensor_t * nlayer)()
            self._layer_arrays.append(arr)
            return arr

        # Token embedding.
        in_embed = make_tensor((voc, hidden))
        load_weight("model.embed_tokens.weight", in_embed)
        weights.in_embed = in_embed.lib_tensor()

        # LM head (tied when not stored separately).
        if "lm_head.weight" in self._name_to_shard:
            out_embed = make_tensor((voc, hidden))
            load_weight("lm_head.weight", out_embed)
            weights.out_embed = out_embed.lib_tensor()
        else:
            weights.out_embed = in_embed.lib_tensor()

        # Final norm.
        out_norm = make_tensor((hidden,))
        load_weight("model.norm.weight", out_norm)
        weights.out_norm_w = out_norm.lib_tensor()

        # Per-layer weights.
        layer_weights = [
            ("attn_norm_w", "input_layernorm.weight", (hidden,)),
            ("attn_q_w", "self_attn.q_proj.weight", (hidden, hidden)),
            ("attn_k_w", "self_attn.k_proj.weight", (nkvh * dh, hidden)),
            ("attn_v_w", "self_attn.v_proj.weight", (nkvh * dh, hidden)),
            ("attn_o_w", "self_attn.o_proj.weight", (hidden, hidden)),
            ("mlp_norm_w", "post_attention_layernorm.weight", (hidden,)),
            ("mlp_gate_w", "mlp.gate_proj.weight", (di, hidden)),
            ("mlp_up_w", "mlp.up_proj.weight", (di, hidden)),
            ("mlp_down_w", "mlp.down_proj.weight", (hidden, di)),
        ]
        for field, suffix, shape in layer_weights:
            arr = make_layer_array()
            setattr(weights, field, arr)
            for i in range(nlayer):
                name = f"model.layers.{i}.{suffix}"
                t = make_tensor(shape)
                load_weight(name, t)
                arr[i] = t.lib_tensor()

        # Optional per-layer attention biases (present in this model).
        bias_weights = [
            ("attn_q_b", "self_attn.q_proj.bias", (hidden,)),
            ("attn_k_b", "self_attn.k_proj.bias", (nkvh * dh,)),
            ("attn_v_b", "self_attn.v_proj.bias", (nkvh * dh,)),
        ]
        for field, suffix, shape in bias_weights:
            arr = make_layer_array()
            setattr(weights, field, arr)
            for i in range(nlayer):
                name = f"model.layers.{i}.{suffix}"
                if name in self._name_to_shard:
                    t = make_tensor(shape)
                    load_weight(name, t)
                    arr[i] = t.lib_tensor()
                # Missing biases stay null (linear handles null bias).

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

        # Fresh KV cache for this generation run.
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

        input_list = [int(x) for x in inputs]
        generated = []
        seq = list(input_list)
        for _ in range(int(max_new_tokens)):
            arr = (ctypes.c_int64 * len(seq))(*seq)
            next_token = int(
                LIB_LLAISYS.llaisysQwen2ModelInfer(self._model, arr, len(seq))
            )
            generated.append(next_token)
            seq = [next_token]
            if next_token in self._eos_ids:
                break

        return input_list + generated

    def __del__(self):
        if getattr(self, "_model", None):
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

