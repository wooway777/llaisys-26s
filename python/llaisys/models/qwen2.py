# from typing import Sequence
# from ..libllaisys import LIB_LLAISYS
# from ..libllaisys import DeviceType

# from pathlib import Path
# import safetensors


# class Qwen2:

#     def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
#         # TODO: Implement model constructor

#         model_path = Path(model_path)

#         for file in sorted(model_path.glob("*.safetensors")):
#             data_ = safetensors.safe_open(file, framework="numpy", device="cpu")
#             for name_ in data_.keys():
#                 ## TODO: load the model weights
#                 pass

#     def generate(
#         self,
#         inputs: Sequence[int],
#         max_new_tokens: int = None,
#         top_k: int = 1,
#         top_p: float = 0.8,
#         temperature: float = 0.8,
#     ):

#         # TODO: Implement generate function

#         return []

import ctypes
import json
from pathlib import Path
from typing import Sequence

from safetensors import safe_open

from ..libllaisys import DataType
from ..libllaisys import DeviceType
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import LlaisysQwen2Meta
from ..libllaisys import llaisysQwen2Model_t
from ..libllaisys import llaisysTensor_t
from ..tensor import Tensor


class Qwen2:
    def __init__(
        self,
        model_path,
        device: DeviceType = DeviceType.CPU,
        max_seq_len: int = 4096,
    ):
        self._device = DeviceType(device)
        self._model: llaisysQwen2Model_t | None = None

        # 这些引用不能删除。C++ 模型借用其底层 Tensor。
        self._weight_tensors: list[Tensor] = []
        self._weight_arrays = {}

        model_path = Path(model_path)
        config_path = model_path / "config.json"

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Missing config.json in model directory: {model_path}"
            )

        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)

        if config.get("model_type") != "qwen2":
            raise ValueError(
                f"Expected a Qwen2 model, got {config.get('model_type')!r}"
            )

        hs = int(config["hidden_size"])
        nh = int(config["num_attention_heads"])
        nkvh = int(config["num_key_value_heads"])

        if hs % nh != 0:
            raise ValueError("hidden_size must divide num_attention_heads")

        self._meta = LlaisysQwen2Meta(
            dtype=DataType.BF16,
            nlayer=int(config["num_hidden_layers"]),
            hs=hs,
            nh=nh,
            nkvh=nkvh,
            dh=hs // nh,
            di=int(config["intermediate_size"]),
            maxseq=min(
                int(max_seq_len),
                int(config["max_position_embeddings"]),
            ),
            voc=int(config["vocab_size"]),
            epsilon=float(config["rms_norm_eps"]),
            theta=float(config["rope_theta"]),
            end_token=int(config["eos_token_id"]),
        )

        device_ids = (ctypes.c_int * 1)(0)

        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(self._meta),
            int(self._device),
            device_ids,
            1,
        )

        if not self._model:
            raise RuntimeError("Failed to create LLAISYS Qwen2 model")

        self._load_weights(model_path)

    def __del__(self):
        model = getattr(self, "_model", None)
        if model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(model)
            self._model = None

    def _make_weight_tensor(self, host_tensor) -> Tensor:
        # safe_open(..., framework="pt") 返回 CPU BF16 Tensor。
        # 此处只使用其 data_ptr() 读取 safetensors 权重，不执行 PyTorch 前向。
        if not host_tensor.is_contiguous():
            host_tensor = host_tensor.contiguous()

        tensor = Tensor(
            tuple(host_tensor.shape),
            dtype=DataType.BF16,
            device=self._device,
            device_id=0,
        )

        tensor.load(host_tensor.data_ptr())
        self._weight_tensors.append(tensor)

        return tensor

    def _load_weights(self, model_path: Path):
        weight_ptr = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
        weights = weight_ptr.contents
        nlayer = self._meta.nlayer

        layer_fields = (
            "attn_norm_w",
            "attn_q_w",
            "attn_q_b",
            "attn_k_w",
            "attn_k_b",
            "attn_v_w",
            "attn_v_b",
            "attn_o_w",
            "mlp_norm_w",
            "mlp_gate_w",
            "mlp_up_w",
            "mlp_down_w",
        )

        handles_type = llaisysTensor_t * nlayer
        arrays = {
            field: handles_type()
            for field in layer_fields
        }

        safetensor_files = sorted(model_path.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(
                f"No .safetensors file found in {model_path}"
            )

        # 当前模型是单文件；此写法也支持未来按 shard 拆分的权重。
        raw_tensors = {}

        for file in safetensor_files:
            # `pt` 只用于 safetensors 读取 BF16 缓冲区。
            # LLAISYS 才执行实际的模型计算。
            with safe_open(
                str(file),
                framework="pt",
                device="cpu",
            ) as data:
                for name in data.keys():
                    raw_tensors[name] = data.get_tensor(name)

        def take(name: str) -> Tensor:
            try:
                host_tensor = raw_tensors.pop(name)
            except KeyError as error:
                raise KeyError(f"Missing model weight: {name}") from error

            return self._make_weight_tensor(host_tensor)

        weights.in_embed = take("model.embed_tokens.weight").lib_tensor()
        weights.out_embed = take("lm_head.weight").lib_tensor()
        weights.out_norm_w = take("model.norm.weight").lib_tensor()

        field_to_suffix = {
            "attn_norm_w": "input_layernorm.weight",
            "attn_q_w": "self_attn.q_proj.weight",
            "attn_q_b": "self_attn.q_proj.bias",
            "attn_k_w": "self_attn.k_proj.weight",
            "attn_k_b": "self_attn.k_proj.bias",
            "attn_v_w": "self_attn.v_proj.weight",
            "attn_v_b": "self_attn.v_proj.bias",
            "attn_o_w": "self_attn.o_proj.weight",
            "mlp_norm_w": "post_attention_layernorm.weight",
            "mlp_gate_w": "mlp.gate_proj.weight",
            "mlp_up_w": "mlp.up_proj.weight",
            "mlp_down_w": "mlp.down_proj.weight",
        }

        for layer in range(nlayer):
            prefix = f"model.layers.{layer}."

            for field, suffix in field_to_suffix.items():
                arrays[field][layer] = take(prefix + suffix).lib_tensor()

        # 必须保存 array 的 Python 引用；否则 ctypes 数组可能被 GC，
        # C++ 端随后会持有悬垂指针。
        self._weight_arrays = arrays

        for field, array in arrays.items():
            setattr(
                weights,
                field,
                ctypes.cast(
                    array,
                    ctypes.POINTER(llaisysTensor_t),
                ),
            )

        if raw_tensors:
            unexpected = ", ".join(sorted(raw_tensors))
            raise ValueError(f"Unexpected weights: {unexpected}")

    def _infer(self, token_ids: Sequence[int]) -> int:
        if not token_ids:
            raise ValueError("infer requires at least one token")

        ids = (ctypes.c_int64 * len(token_ids))(*token_ids)

        return int(
            LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model,
                ids,
                len(token_ids),
            )
        )

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> list[int]:
        if not inputs:
            raise ValueError("inputs must not be empty")

        if max_new_tokens is None:
            max_new_tokens = 128

        # Assignment 3 的 C API 只提供 argmax，因此它实现的是 greedy decoding。
        # 参数先保留以对齐测试接口；top-k/top-p/temperature 采样属于扩展功能。
        del top_k, top_p, temperature

        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

        result = [int(token) for token in inputs]

        # Prefill：一次处理完整 prompt。
        next_token = self._infer(result)

        for _ in range(max_new_tokens):
            result.append(next_token)

            if next_token == self._meta.end_token:
                break

            # Decode：只处理刚生成的一个 token，旧 K/V 从 Cache 读取。
            next_token = self._infer([next_token])

        return result