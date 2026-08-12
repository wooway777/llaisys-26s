from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType
from ..libllaisys import LlaisysQwen2Meta
from ..libllaisys import llaisysDeviceType_t
from ..libllaisys import DataType
from ctypes import byref, c_int

import torch
from ctypes import c_size_t
from ..libllaisys import DataType

import json
import re 

from pathlib import Path
import safetensors
from ctypes import byref, c_int, c_int64, c_size_t

def _torch_dtype_to_llaisys_dtype(dtype):
    if dtype == torch.bfloat16:
        return DataType.BF16
    if dtype == torch.float16:
        return DataType.F16
    if dtype == torch.float32:
        return DataType.F32

    raise ValueError(f"Unsupported torch dtype: {dtype}")

def _llaisys_tensor_shape(tensor) -> tuple[int, ...]:
    ndim = int(LIB_LLAISYS.tensorGetNdim(tensor))
    buf = (c_size_t * ndim)()
    LIB_LLAISYS.tensorGetShape(tensor, buf)
    return tuple(int(buf[i]) for i in range(ndim))

def _llaisys_tensor_dtype(tensor) -> DataType:
    return DataType(LIB_LLAISYS.tensorGetDataType(tensor))


def _dtype_from_meta_name(dtype_name: str):
    if dtype_name in ("bf16", "bfloat16"):
        return DataType.BF16
    if dtype_name in ("f16", "float16"):
        return DataType.F16
    if dtype_name in ("f32", "float32"):
        return DataType.F32
    raise ValueError(f"Unsupported Qwen2 dtype: {dtype_name}")

def _to_ctypes_meta(meta: dict) -> LlaisysQwen2Meta:
    return LlaisysQwen2Meta(
        _dtype_from_meta_name(meta["dtype"]),
        meta["nlayer"],
        meta["hs"],
        meta["nh"],
        meta["nkvh"],
        meta["dh"],
        meta["di"],
        meta["maxseq"],
        meta["voc"],
        meta["epsilon"],
        meta["theta"],
        meta["end_token"],
    )

def _load_config(model_path: Path) -> dict:
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

def _build_meta_from_config(config: dict) -> dict:
    hidden_size = config["hidden_size"]
    num_heads = config["num_attention_heads"]

    return {
        "dtype": "bf16" if config.get("torch_dtype") == "bfloat16" else config.get("torch_dtype"),
        "nlayer": config["num_hidden_layers"],
        "hs": hidden_size,
        "nh": num_heads,
        "nkvh": config["num_key_value_heads"],
        "dh": hidden_size // num_heads,
        "di": config["intermediate_size"],
        "maxseq": config["max_position_embeddings"],
        "voc": config["vocab_size"],
        "epsilon": config["rms_norm_eps"],
        "theta": config["rope_theta"],
        "end_token": config["eos_token_id"],
    }

def _scan_safetensors(model_path: Path) -> dict:
    weights = {}

    for file in sorted(model_path.glob("*.safetensors")):
        with safetensors.safe_open(file, framework="numpy", device="cpu") as f:
            for name in f.keys():
                slice_ = f.get_slice(name)
                weights[name] = {
                    "file": str(file),
                    "dtype": slice_.get_dtype(),
                    "shape": tuple(slice_.get_shape()),
                }

    return weights

def _map_weight_name(name: str):
    if name == "model.embed_tokens.weight":
        return ("in_embed", None)

    if name == "lm_head.weight":
        return ("out_embed", None)

    if name == "model.norm.weight":
        return ("out_norm_w", None)

    pattern = re.compile(r"model\.layers\.(\d+)\.(.+)")
    match = pattern.fullmatch(name)

    if not match:
        return (None, None)

    layer = int(match.group(1))
    suffix = match.group(2)

    suffix_map = {
        "input_layernorm.weight": "attn_norm_w",
        "post_attention_layernorm.weight": "mlp_norm_w",

        "self_attn.q_proj.weight": "attn_q_w",
        "self_attn.q_proj.bias": "attn_q_b",
        "self_attn.k_proj.weight": "attn_k_w",
        "self_attn.k_proj.bias": "attn_k_b",
        "self_attn.v_proj.weight": "attn_v_w",
        "self_attn.v_proj.bias": "attn_v_b",
        "self_attn.o_proj.weight": "attn_o_w",

        "mlp.gate_proj.weight": "mlp_gate_w",
        "mlp.up_proj.weight": "mlp_up_w",
        "mlp.down_proj.weight": "mlp_down_w",
    }

    return (suffix_map.get(suffix), layer)

class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        # TODO: Implement model constructor

        self.model_path = Path(model_path)
        self.device = device 

        self.config = _load_config(self.model_path)
        self.meta = _build_meta_from_config(self.config)

        self._c_meta = _to_ctypes_meta(self.meta)

        device_ids = (c_int * 1)(0)

        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self._c_meta),
            llaisysDeviceType_t(device),
            device_ids,
            c_int(1),
        )

        if not self._model:
            raise RuntimeError("Failed to create LLAISYS Qwen2 model")

        self._weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)

        if not self._weights:
            raise RuntimeError("Failed to get LLAISYS Qwen2 weights")

        self.weight_infos = _scan_safetensors(self.model_path)

        self.weight_map = {}

        for name, info in self.weight_infos.items():
            field, layer = _map_weight_name(name)

            if field is None:
                print(f"[Qwen2] Unmapped weight: {name} {info['shape']}")
                continue

            self.weight_map[name] = {
                "field": field,
                "layer": layer,
                "dtype": info["dtype"],
                "shape": info["shape"],
                "file": info["file"],
            }

        self._print_summary()
        self._load_all_weights()

    def __del__(self):
        if hasattr(self, "_model") and self._model:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

    def _print_summary(self):
        print("[Qwen2] Model meta:")
        for key, value in self.meta.items():
            print(f"  {key}: {value}")

        print(f"[Qwen2] Total weights: {len(self.weight_infos)}")
        print(f"[Qwen2] Mapped weights: {len(self.weight_map)}")

        for name in sorted(self.weight_map.keys())[:20]:
            item = self.weight_map[name]
            print(
                f"  {name} -> field={item['field']}, "
                f"layer={item['layer']}, shape={item['shape']}, dtype={item['dtype']}"
            )

    def _target_tensor_for_weight(self, name: str):
        item = self.weight_map[name]
        field = item["field"]
        layer = item["layer"]

        weights = self._weights.contents

        value = getattr(weights, field)

        if layer is None:
            return value

        return value[layer]

    def _load_one_weight(self, name: str, torch_tensor):
        if name not in self.weight_map:
            raise KeyError(f"Unmapped weight: {name}")

        target = self._target_tensor_for_weight(name)

        expected_shape = _llaisys_tensor_shape(target)
        actual_shape = tuple(int(x) for x in torch_tensor.shape)

        if expected_shape != actual_shape:
            raise ValueError(
                f"Shape mismatch for {name}: "
                f"backend expects {expected_shape}, safetensors has {actual_shape}"
            )

        expected_dtype = _llaisys_tensor_dtype(target)
        actual_dtype = _torch_dtype_to_llaisys_dtype(torch_tensor.dtype)

        if expected_dtype != actual_dtype:
            raise ValueError(
                f"Dtype mismatch for {name}: "
                f"backend expects {expected_dtype}, safetensors has {actual_dtype}"
            )

        if not torch_tensor.is_contiguous():
            torch_tensor = torch_tensor.contiguous()

        LIB_LLAISYS.tensorLoad(target, torch_tensor.data_ptr())

    def _load_all_weights(self):
        expected_count = 3 + self.meta["nlayer"] * 12

        if len(self.weight_map) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} mapped weights, got {len(self.weight_map)}"
            )

        loaded = 0

        for file in sorted(self.model_path.glob("*.safetensors")):
            print(f"[Qwen2] Loading weights from {file}")

            with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    tensor = f.get_tensor(name)

                    self._load_one_weight(name, tensor)

                    loaded += 1
                    if loaded % 20 == 0:
                        print(f"[Qwen2] Loaded {loaded} weights...")

        if loaded != expected_count:
            raise RuntimeError(f"Expected to load {expected_count} weights, loaded {loaded}")

        print(f"[Qwen2] Loaded all {loaded} weights into backend.")

    def _infer_once(self, token_ids: Sequence[int]) -> int:
        if len(token_ids) == 0:
            raise ValueError("token_ids must not be empty")

        arr = (c_int64 * len(token_ids))(*[int(x) for x in token_ids])

        next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
            self._model,
            arr,
            c_size_t(len(token_ids)),
        )

        return int(next_token)

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if top_k != 1:
            raise NotImplementedError("Only argmax generation with top_k=1 is supported for now.")

        if max_new_tokens is None:
            max_new_tokens = 128

        if max_new_tokens <= 0:
            return [int(x) for x in inputs]

        outputs = [int(x) for x in inputs]

        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

        next_token = self._infer_once(outputs)
        outputs.append(next_token)

        if next_token == self.meta["end_token"]:
            return outputs

        for _ in range(max_new_tokens - 1):
            next_token = self._infer_once([next_token])
            outputs.append(next_token)

            if next_token == self.meta["end_token"]:
                break

        return outputs
