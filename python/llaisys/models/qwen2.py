import ctypes
from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType
from ..libllaisys import DataType

from pathlib import Path
import safetensors
import json
import torch
import numpy as np

from ..libllaisys import LlaisysQwen2Meta, LlaisysQwen2Weights
from ..libllaisys import llaisysDataType_t, llaisysDeviceType_t


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        """
        Initialize the Qwen2 model.

        Args:
            model_path (str): The path to the model directory.
            device (DeviceType): The device to run the model on. Defaults to DeviceType.CPU.
        """
        model_path = Path(model_path)
        # Load model configuration
        config_path = model_path / "config.json"
        with open(config_path, "r") as f:
            config = json.load(f)
        datatype_str = config.get("torch_dtype", "bfloat16")
        datatype = {
            "bfloat16": DataType.BF16,
            "float16": DataType.F16,
            "float32": DataType.F32,
        }.get(datatype_str, DataType.BF16)
        self.maxseq = config.get("max_position_embeddings", 32768)
        # eos_token_id may be a list (e.g. [151645, 151643]); use the primary one
        eos_token_id = config.get("eos_token_id", 151643)
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]
        meta = LlaisysQwen2Meta(
            dtype=datatype,
            nlayer=config.get("num_hidden_layers", 32),
            hs=config.get("hidden_size", 4096),
            nh=config.get("num_attention_heads", 32),
            nkvh=config.get("num_key_value_heads", 32),
            dh=config.get("hidden_size", 4096) // config.get("num_attention_heads", 32),
            di=config.get("intermediate_size", 4096),
            maxseq=self.maxseq,
            voc=config.get("vocab_size", 151936),
            epsilon=config.get("rms_norm_eps", 1e-6),
            theta=config.get("rope_theta", 10000.0),
            end_token=eos_token_id
        )
        self.end_token = meta.end_token
        
        self.model = LIB_LLAISYS.llaisysQwen2ModelCreate(ctypes.byref(meta), ctypes.c_int(device), None, 0)

        weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self.model).contents

        # tensorLoad copies into the tensor using the current device context,
        # so activate the model's device before loading weights.
        LIB_LLAISYS.llaisysSetContextRuntime(llaisysDeviceType_t(device), 0)

        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="pt", device="cpu")
            for name_ in data_.keys():
                ## load the model weights
                t = data_.get_tensor(name_)
                if t.dtype == torch.bfloat16:
                    # bf16 has no numpy dtype; view as uint16 to copy raw bits
                    arr = t.view(torch.uint16).numpy()
                else:
                    arr = np.ascontiguousarray(t.numpy())

                # Tensors were pre-allocated by the C++ backend on the target
                # device; locate the handle by name and copy the data in.
                if name_ == "model.embed_tokens.weight":
                    tensor = weights.in_embed
                elif name_ == "lm_head.weight":
                    tensor = weights.out_embed
                elif name_ == "model.norm.weight":
                    tensor = weights.out_norm_w
                else:
                    # per-layer weights: model.layers.{i}.{field}
                    layer_fields = {
                        "input_layernorm.weight": "attn_norm_w",
                        "self_attn.q_proj.weight": "attn_q_w",
                        "self_attn.q_proj.bias": "attn_q_b",
                        "self_attn.k_proj.weight": "attn_k_w",
                        "self_attn.k_proj.bias": "attn_k_b",
                        "self_attn.v_proj.weight": "attn_v_w",
                        "self_attn.v_proj.bias": "attn_v_b",
                        "self_attn.o_proj.weight": "attn_o_w",
                        "post_attention_layernorm.weight": "mlp_norm_w",
                        "mlp.gate_proj.weight": "mlp_gate_w",
                        "mlp.up_proj.weight": "mlp_up_w",
                        "mlp.down_proj.weight": "mlp_down_w",
                    }
                    parts = name_.split(".")
                    layer = int(parts[2])
                    field = layer_fields[".".join(parts[3:])]
                    tensor = getattr(weights, field)[layer]

                LIB_LLAISYS.tensorLoad(tensor, arr.ctypes.data)

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):

        # Greedy decoding: ask the C++ backend for the next token given the
        # full token sequence so far, until end_token or max_new_tokens.
        tokens = list(inputs)
        if max_new_tokens is None:
            max_new_tokens = self.maxseq - len(tokens)

        for _ in range(max_new_tokens):
            token_buf = (ctypes.c_int64 * len(tokens))(*tokens)
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self.model, token_buf, ctypes.c_size_t(len(tokens))
            )
            tokens.append(next_token)
            if next_token == self.end_token:
                break

        return tokens
