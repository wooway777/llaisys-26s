import ctypes
import json
from ctypes import byref, c_int, c_int64, c_size_t, c_void_p
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from safetensors import safe_open

from ..libllaisys import (
    LIB_LLAISYS,
    DataType,
    DeviceType,
    LlaisysQwen2Meta,
    LlaisysQwen2Weights,
    llaisysTensor_t,
)
from ..tensor import Tensor


class Qwen2:
    _DTYPE_MAP = {
        "bfloat16": (DataType.BF16, "BF16"),
        "bf16": (DataType.BF16, "BF16"),
        "float16": (DataType.F16, "F16"),
        "fp16": (DataType.F16, "F16"),
        "float32": (DataType.F32, "F32"),
        "fp32": (DataType.F32, "F32"),
    }

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self._model: Any = None
        self._weight_tensors: Dict[str, Tensor] = {}
        self._closed = False

        try:
            self._model_path = Path(model_path)
            self._device = DeviceType(device)
            self._device_id = 0
            self._load_config()
            self._load_weights()
            self._build_weights()
        except Exception:
            self.close()
            raise

    def _load_config(self):
        config_path = self._model_path / "config.json"
        assert config_path.is_file(), FileNotFoundError()
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        assert config["model_type"] == 'qwen2'
        assert config["hidden_act"] == "silu"
        assert not config["use_sliding_window"]

        assert config['torch_dtype'] in self._DTYPE_MAP
        self._dtype, self._safetensors_dtype = self._DTYPE_MAP[config['torch_dtype']]

        self._nlayer = int(config["num_hidden_layers"])
        self._hs = int(config["hidden_size"])
        self._nh = int(config["num_attention_heads"])
        self._nkvh = int(config["num_key_value_heads"])
        self._dh = int(self._hs // self._nh)
        self._di = int(config["intermediate_size"])
        self._maxseq = int(config["max_position_embeddings"])
        self._voc = int(config["vocab_size"])
        self._epsilon = float(config["rms_norm_eps"])
        self._theta = float(config["rope_theta"])
        self._tie_word_embeddings = bool(config["tie_word_embeddings"])
        self._end_token = int(config["eos_token_id"])

        assert (
            self._nlayer > 0
            and self._hs > 0
            and self._nh > 0
            and self._nkvh > 0
            and self._dh > 0
            and self._di > 0
            and self._maxseq > 0
            and self._voc > 0
        )
        assert (
            self._hs == self._nh * self._dh and self._nh % self._nkvh == 0
        )

    def _expected_shapes(self) -> Dict[str, Tuple[int, ...]]:
        q_dim = self._nh * self._dh
        kv_dim = self._nkvh * self._dh
        shapes = {
            "model.embed_tokens.weight": (self._voc, self._hs),
            "lm_head.weight": (self._voc, self._hs),
            "model.norm.weight": (self._hs,),
        }
        for layer in range(self._nlayer):
            prefix = f"model.layers.{layer}"
            shapes.update(
                {
                    f"{prefix}.input_layernorm.weight": (self._hs,),
                    f"{prefix}.self_attn.q_proj.weight": (q_dim, self._hs),
                    f"{prefix}.self_attn.q_proj.bias": (q_dim,),
                    f"{prefix}.self_attn.k_proj.weight": (kv_dim, self._hs),
                    f"{prefix}.self_attn.k_proj.bias": (kv_dim,),
                    f"{prefix}.self_attn.v_proj.weight": (kv_dim, self._hs),
                    f"{prefix}.self_attn.v_proj.bias": (kv_dim,),
                    f"{prefix}.self_attn.o_proj.weight": (self._hs, q_dim),
                    f"{prefix}.post_attention_layernorm.weight": (self._hs,),
                    f"{prefix}.mlp.gate_proj.weight": (self._di, self._hs),
                    f"{prefix}.mlp.up_proj.weight": (self._di, self._hs),
                    f"{prefix}.mlp.down_proj.weight": (self._hs, self._di),
                }
            )
        return shapes

    def _load_weights(self):
        expected_shapes = self._expected_shapes()
        files = sorted(self._model_path.glob("*.safetensors"))
        assert files, FileNotFoundError()

        for file in files:
            with safe_open(file, framework="pt", device="cpu") as data:
                for name in data.keys():
                    if name not in expected_shapes:
                        continue
                    assert name not in self._weight_tensors
                    tensor_slice = data.get_slice(name)
                    shape = tuple(int(dim) for dim in tensor_slice.get_shape())
                    dtype = tensor_slice.get_dtype()
                    assert shape == expected_shapes[name], f'Shape mismatch for weight: {name}'
                    assert dtype == self._safetensors_dtype, f'Dtype mismatch for weight: {name}'

                    source = data.get_tensor(name).contiguous()
                    tensor = Tensor(
                        shape,
                        dtype=self._dtype,
                        device=self._device,
                        device_id=self._device_id,
                    )
                    tensor.load(c_void_p(source.data_ptr()))
                    self._weight_tensors[name] = tensor

        assert set(expected_shapes.keys()) <= set(self._weight_tensors.keys())

    def _build_weights(self):
        weights = LlaisysQwen2Weights()
        weights.in_embed = self._weight_tensors[
            "model.embed_tokens.weight"
        ].lib_tensor()
        weights.out_embed = self._weight_tensors["lm_head.weight"].lib_tensor()
        weights.out_norm_w = self._weight_tensors["model.norm.weight"].lib_tensor()

        layer_field_map = {
            "attn_norm_w": "model.layers.{}.input_layernorm.weight",
            "attn_q_w": "model.layers.{}.self_attn.q_proj.weight",
            "attn_q_b": "model.layers.{}.self_attn.q_proj.bias",
            "attn_k_w": "model.layers.{}.self_attn.k_proj.weight",
            "attn_k_b": "model.layers.{}.self_attn.k_proj.bias",
            "attn_v_w": "model.layers.{}.self_attn.v_proj.weight",
            "attn_v_b": "model.layers.{}.self_attn.v_proj.bias",
            "attn_o_w": "model.layers.{}.self_attn.o_proj.weight",
            "mlp_norm_w": "model.layers.{}.post_attention_layernorm.weight",
            "mlp_gate_w": "model.layers.{}.mlp.gate_proj.weight",
            "mlp_up_w": "model.layers.{}.mlp.up_proj.weight",
            "mlp_down_w": "model.layers.{}.mlp.down_proj.weight",
        }
        array_type = llaisysTensor_t * self._nlayer
        for field, name_template in layer_field_map.items():
            array = array_type(
                *(
                    self._weight_tensors[name_template.format(layer)].lib_tensor()
                    for layer in range(self._nlayer)
                )
            )
            setattr(weights, field, array)
        self._weights = weights

    def _create_model(self, maxseq: int):
        self._destroy_model()
        meta = LlaisysQwen2Meta(
            self._dtype,
            self._nlayer,
            self._hs,
            self._nh,
            self._nkvh,
            self._dh,
            self._di,
            maxseq,
            self._voc,
            self._epsilon,
            self._theta,
            self._end_token,
        )
        device_ids = (c_int * 1)(self._device_id)
        model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(meta), self._device, device_ids, 1
        )
        assert model
        try:
            weights = LIB_LLAISYS.llaisysQwen2ModelWeights(model)
            assert weights
            ctypes.memmove(weights, byref(self._weights), ctypes.sizeof(self._weights))
        except Exception:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(model)
            raise
        self._model = model

    def _destroy_model(self):
        if self._model is not None:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int | None = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ) -> List[int]:
        assert not self._closed
        assert inputs
        tokens = []
        for token in inputs:
            value = int(token)
            assert value >= 0 and value < self._voc
            tokens.append(value)

        if max_new_tokens is None:
            max_new_tokens = min(128, self._maxseq - len(tokens))
        assert max_new_tokens > 0
        assert top_k > 0 and 0 < top_p <= 1 and temperature > 0
        assert len(tokens) + max_new_tokens <= self._maxseq
        if max_new_tokens == 0:
            return tokens

        self._create_model(len(tokens) + max_new_tokens)
        output = list(tokens)
        pending = tokens
        try:
            for _ in range(max_new_tokens):
                token_buffer = (c_int64 * len(pending))(*pending)
                token = int(
                    LIB_LLAISYS.llaisysQwen2ModelInfer(
                        self._model,
                        token_buffer,
                        c_size_t(len(pending)),
                    )
                )
                assert token >= 0 and token < self._voc
                output.append(token)
                if token == self._end_token:
                    break
                pending = [token]
        finally:
            self._destroy_model()
        return output

    def close(self):
        if self._closed:
            return
        self._destroy_model()
        self._weight_tensors.clear()
        self._closed = True

    def __enter__(self):
        assert not self._closed
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
