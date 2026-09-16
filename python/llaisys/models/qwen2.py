import json
from ctypes import byref, c_int, c_int64, c_size_t
from pathlib import Path
from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType

from pathlib import Path
import safetensors


from safetensors import safe_open

from ..libllaisys import LIB_LLAISYS, DataType, DeviceType
from ..libllaisys.qwen2 import LlaisysQwen2Meta
from ..tensor import Tensor




_DTYPE_MAP = {
    "bfloat16": DataType.BF16,
    "float16": DataType.F16,
    "float32": DataType.F32,
}


_LAYER_FIELDS = {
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


_GLOBAL_FIELDS = {
    "model.embed_tokens.weight": "in_embed",
    "lm_head.weight": "out_embed",
    "model.norm.weight": "out_norm_w",
}

_MAX_SEQ = 2048


def _load_into(handle, torch_tensor):
    """Copy a torch tensor into a C++-side weight tensor (host to device)."""
    wrapper = Tensor(tensor=handle)
    wrapper.load(torch_tensor.data_ptr())
    wrapper._tensor = None
class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        # TODO: Implement model constructor

        model_path = Path(model_path)

        with open(model_path / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        # eos may be a single id or a list in generation_config.json
        eos = config.get("eos_token_id")
        gen_config_path = model_path / "generation_config.json"
        if gen_config_path.exists():
            with open(gen_config_path, "r", encoding="utf-8") as f:
                eos = json.load(f).get("eos_token_id", eos)
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        eos_ids.discard(None)
        self._eos_ids = eos_ids

        nh = config["num_attention_heads"]
        hs = config["hidden_size"]
        meta = LlaisysQwen2Meta()
        meta.dtype = _DTYPE_MAP[config.get("torch_dtype", "bfloat16")]
        meta.nlayer = config["num_hidden_layers"]
        meta.hs = hs
        meta.nh = nh
        meta.nkvh = config["num_key_value_heads"]
        meta.dh = hs // nh
        meta.di = config["intermediate_size"]
        meta.maxseq = min(config.get("max_position_embeddings", _MAX_SEQ), _MAX_SEQ)
        meta.voc = config["vocab_size"]
        meta.epsilon = config["rms_norm_eps"]
        meta.theta = float(config.get("rope_theta", 10000.0))
        meta.end_token = sorted(eos_ids)[0] if eos_ids else -1

        device_ids = (c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(meta), device, device_ids, 1
        )
        if not self._model:
            raise RuntimeError("Failed to create Qwen2 model")

        weights = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents

        loaded = set()

        for file in sorted(model_path.glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as data:
                for name in data.keys():
                    tensor = data.get_tensor(name)
                    if name in _GLOBAL_FIELDS:
                        _load_into(getattr(weights, _GLOBAL_FIELDS[name]), tensor)
                        loaded.add(name)
                        continue
                    parts = name.split(".")
                    # model.layers.{i}.{suffix...}
                    if parts[:2] == ["model", "layers"]:
                        layer_idx = int(parts[2])
                        suffix = ".".join(parts[3:])
                        field = _LAYER_FIELDS.get(suffix)
                        if field is not None:
                            _load_into(getattr(weights, field)[layer_idx], tensor)
                            loaded.add(name)

        # tie_word_embeddings: reuse embedding weights as the output head
        if "lm_head.weight" not in loaded and "model.embed_tokens.weight" in loaded:
            for file in sorted(model_path.glob("*.safetensors")):
                with safe_open(file, framework="pt", device="cpu") as data:
                    if "model.embed_tokens.weight" in data.keys():
                        _load_into(
                            weights.out_embed,
                            data.get_tensor("model.embed_tokens.weight"),
                        )
                        loaded.add("lm_head.weight(tied)")
                        break

    def __del__(self):
        try:
            if getattr(self, "_model", None):
                LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
                self._model = None
        except Exception:
            pass

    def _infer(self, tokens):
        arr = (c_int64 * len(tokens))(*tokens)
        return int(LIB_LLAISYS.llaisysQwen2ModelInfer(self._model, arr, c_size_t(len(tokens))))

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):

        # TODO: Implement generate function

        if max_new_tokens is None:
            max_new_tokens = 20

        outputs = list(inputs)
        next_token = self._infer(list(inputs))
        outputs.append(next_token)

        while len(outputs) - len(inputs) < max_new_tokens and next_token not in self._eos_ids:
            next_token = self._infer([next_token])
            outputs.append(next_token)

        return outputs
