from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType

from pathlib import Path
import safetensors

import json
from ctypes import byref, c_int, c_int64, c_size_t, c_void_p

from ..libllaisys import DataType
from ..libllaisys import LlaisysQwen2Meta

from math import prod

import numpy as np
import struct
import weakref


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        # TODO: Implement model constructor
        self._model = None
        self._weights = None
        self._device = DeviceType(device)

        config_path = Path(model_path) / "config.json"

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Model config not found: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)

        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        num_kv_heads = int(config["num_key_value_heads"])

        if hidden_size % num_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads"
            )

        head_dim = hidden_size // num_heads
        eos_token = config["eos_token_id"]

        if isinstance(eos_token, list):
            if not eos_token:
                raise ValueError("eos_token_id must not be empty")
            eos_token = eos_token[0]

        self._meta = LlaisysQwen2Meta(
            dtype=int(DataType.BF16),
            nlayer=int(config["num_hidden_layers"]),
            hs=hidden_size,
            nh=num_heads,
            nkvh=num_kv_heads,
            dh=head_dim,
            di=int(config["intermediate_size"]),
            maxseq=int(config["max_position_embeddings"]),
            voc=int(config["vocab_size"]),
            epsilon=float(config["rms_norm_eps"]),
            theta=float(config["rope_theta"]),
            end_token=int(eos_token),
        )

        device_ids = (c_int * 1)(0)

        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self._meta),
            int(self._device),
            device_ids,
            1,
        )

        if not self._model:
            raise RuntimeError("Failed to create Qwen2 model")

        self._weights = LIB_LLAISYS.llaisysQwen2ModelWeights(
            self._model
        )

        if not self._weights:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(
                self._model
            )
            self._model = None
            raise RuntimeError(
                "Failed to get Qwen2 model weights"
            )

        # Python 对象销毁时自动调用 C API 释放模型。
        self._finalizer = weakref.finalize(
            self,
            LIB_LLAISYS.llaisysQwen2ModelDestroy,
            self._model,
        )

        model_path = Path(model_path)

        weights = self._weights.contents
        loaded_weights = set()

        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="numpy", device="cpu")
            # 读取 safetensors 文件头(每个文件只读取一次)，获得每个权重的原始字节位置，放在内循环外效率更高。
            with file.open("rb") as stream:
                header_size_data = stream.read(8)

                if len(header_size_data) != 8:
                    raise RuntimeError(f"Invalid safetensors file: {file}")

                header_size = struct.unpack(
                    "<Q",
                    header_size_data,
                )[0]

                header_data = stream.read(header_size)
                header = json.loads(
                    header_data.decode("utf-8")
                )

            data_start = 8 + header_size

            # 只读映射文件，不转换 BF16 数据。
            mapped_file = np.memmap(
                file,
                dtype=np.uint8,
                mode="r",
            )

            print(f"Loading weights from {file.name}...")

            for name_ in data_.keys():
                # TODO: load the model weights
                if name_ in loaded_weights:
                    raise RuntimeError(
                        f"Duplicate model weight: {name_}"
                    )

                # 找到该权重在 C++ 模型中的目标张量。
                if name_ == "model.embed_tokens.weight":
                    target = weights.in_embed
                elif name_ == "lm_head.weight":
                    target = weights.out_embed
                elif name_ == "model.norm.weight":
                    target = weights.out_norm_w
                elif name_.startswith("model.layers."):
                    parts = name_.split(".")

                    if len(parts) < 4:
                        raise RuntimeError(
                            f"Invalid weight name: {name_}"
                        )

                    layer = int(parts[2])

                    if (
                        layer < 0
                        or layer >= int(self._meta.nlayer)
                    ):
                        raise RuntimeError(
                            f"Invalid layer number in {name_}"
                        )

                    suffix = ".".join(parts[3:])

                    layer_targets = {
                        "input_layernorm.weight":
                            weights.attn_norm_w[layer],

                        "self_attn.q_proj.weight":
                            weights.attn_q_w[layer],

                        "self_attn.q_proj.bias":
                            weights.attn_q_b[layer],

                        "self_attn.k_proj.weight":
                            weights.attn_k_w[layer],

                        "self_attn.k_proj.bias":
                            weights.attn_k_b[layer],

                        "self_attn.v_proj.weight":
                            weights.attn_v_w[layer],

                        "self_attn.v_proj.bias":
                            weights.attn_v_b[layer],

                        "self_attn.o_proj.weight":
                            weights.attn_o_w[layer],

                        "post_attention_layernorm.weight":
                            weights.mlp_norm_w[layer],

                        "mlp.gate_proj.weight":
                            weights.mlp_gate_w[layer],

                        "mlp.up_proj.weight":
                            weights.mlp_up_w[layer],

                        "mlp.down_proj.weight":
                            weights.mlp_down_w[layer],
                    }

                    if suffix not in layer_targets:
                        raise RuntimeError(
                            f"Unknown layer weight: {name_}"
                        )

                    target = layer_targets[suffix]
                else:
                    raise RuntimeError(
                        f"Unknown model weight: {name_}"
                    )

                tensor_info = header[name_]

                if tensor_info["dtype"] != "BF16":
                    raise TypeError(
                        f"{name_} has unsupported dtype "
                        f"{tensor_info['dtype']}"
                    )

                file_shape = tuple(
                    int(value)
                    for value in tensor_info["shape"]
                )

                # 检查文件形状与 C++ 张量形状是否相同。
                ndim = int(
                    LIB_LLAISYS.tensorGetNdim(target)
                )

                shape_buffer = (c_size_t * ndim)()

                LIB_LLAISYS.tensorGetShape(
                    target,
                    shape_buffer,
                )

                target_shape = tuple(
                    int(shape_buffer[index])
                    for index in range(ndim)
                )

                if file_shape != target_shape:
                    raise ValueError(
                        f"Shape mismatch for {name_}: "
                        f"file={file_shape}, "
                        f"backend={target_shape}"
                    )

                begin, end = (
                    int(value)
                    for value
                    in tensor_info["data_offsets"]
                )

                byte_count = end - begin
                expected_bytes = prod(file_shape) * 2

                if byte_count != expected_bytes:
                    raise ValueError(
                        f"Byte size mismatch for {name_}: "
                        f"file={byte_count}, "
                        f"expected={expected_bytes}"
                    )

                absolute_begin = data_start + begin
                absolute_end = data_start + end

                if (
                    absolute_begin < data_start
                    or absolute_end > mapped_file.size
                ):
                    raise ValueError(
                        f"Invalid data offsets for {name_}"
                    )

                source = c_void_p(
                    int(mapped_file.ctypes.data)
                    + absolute_begin
                )

                # 同步复制原始 BF16 数据到 C++ 张量。
                LIB_LLAISYS.tensorLoad(
                    target,
                    source,
                )

                loaded_weights.add(name_)

            # 当前文件的全部权重复制完成后释放映射。
            del mapped_file

        expected_weight_count = (
            3 + int(self._meta.nlayer) * 12
        )

        if len(loaded_weights) != expected_weight_count:
            raise RuntimeError(
                f"Expected {expected_weight_count} weights, "
                f"but loaded {len(loaded_weights)}"
            )

        print(
            f"Successfully loaded "
            f"{len(loaded_weights)} weights."
        )

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):

        # TODO: Implement generate function
        # 当前作业要求使用 argmax，采样参数暂时只保留接口。
        if self._model is None:
            raise RuntimeError(
                "Qwen2 model has already been destroyed"
            )

        tokens = [int(token) for token in inputs]

        if not tokens:
            raise ValueError(
                "Input token sequence must not be empty"
            )

        if max_new_tokens is None:
            max_new_tokens = 128

        max_new_tokens = int(max_new_tokens)

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens must not be negative"
            )

        if len(tokens) > int(self._meta.maxseq):
            raise ValueError(
                "Input sequence exceeds the model limit"
            )

        for _ in range(max_new_tokens):
            if len(tokens) >= int(self._meta.maxseq):
                break

            # 将当前完整 Token 序列交给 C++ 后端。
            token_buffer = (c_int64 * len(tokens))(
                *tokens
            )

            next_token = int(
                LIB_LLAISYS.llaisysQwen2ModelInfer(
                    self._model,
                    token_buffer,
                    len(tokens),
                )
            )

            if next_token < 0:
                raise RuntimeError(
                    "Qwen2 backend inference failed"
                )

            tokens.append(next_token)

            if next_token == int(self._meta.end_token):
                break

        return tokens
