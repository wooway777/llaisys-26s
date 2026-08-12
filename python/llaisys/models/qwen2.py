from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import safetensors
import torch

from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DataType, DeviceType
from ..libllaisys.qwen2 import LlaisysQwen2Meta

llaisysTensor_t = ctypes.c_void_p


def _dtype_is_bf16(dt) -> bool:
    return int(dt) == int(DataType.BF16)


def _dtype_is_f16(dt) -> bool:
    return int(dt) == int(DataType.F16)


def _dtype_is_f32(dt) -> bool:
    return int(dt) == int(DataType.F32)


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self.lib = LIB_LLAISYS
        self.device = device

        model_path = Path(model_path)
        cfg_path = model_path / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_path}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        nlayer = int(cfg["num_hidden_layers"])
        hs = int(cfg["hidden_size"])
        nh = int(cfg["num_attention_heads"])
        nkvh = int(cfg.get("num_key_value_heads", nh))
        di = int(cfg["intermediate_size"])
        maxseq = int(cfg.get("max_position_embeddings", 32768))
        voc = int(cfg["vocab_size"])
        dh = hs // nh
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))

        eos = cfg.get("eos_token_id", -1)
        end_token = int(eos[0]) if isinstance(eos, list) else int(eos)
        dtype = DataType.BF16

        self.meta = LlaisysQwen2Meta(
            dtype=int(dtype),
            nlayer=nlayer,
            hs=hs,
            nh=nh,
            nkvh=nkvh,
            dh=dh,
            di=di,
            maxseq=maxseq,
            voc=voc,
            epsilon=eps,
            theta=theta,
            end_token=end_token,
        )

        self.lib.tensorLoad.argtypes = [llaisysTensor_t, ctypes.c_void_p]
        self.lib.tensorLoad.restype = None
        self.lib.tensorGetData.argtypes = [llaisysTensor_t]
        self.lib.tensorGetData.restype = ctypes.c_void_p

        self.model = self.lib.llaisysQwen2ModelCreate(ctypes.byref(self.meta), int(device), None, 0)
        if not self.model:
            raise RuntimeError("Failed to create backend Qwen2 model")

        self.weights = self.lib.llaisysQwen2ModelWeights(self.model).contents

        def to_backend_bits(arr: np.ndarray) -> np.ndarray:
            if _dtype_is_bf16(dtype):
                if arr.dtype == np.uint16:
                    return np.ascontiguousarray(arr)
                if str(arr.dtype) == "bfloat16":
                    return np.ascontiguousarray(arr.view(np.uint16))
                if arr.dtype == np.float32:
                    x = arr.astype(np.float32, copy=False)
                    bits = x.view(np.uint32)
                    rb = (0x7FFF + ((bits >> 16) & 1)).astype(np.uint32)
                    bf16 = ((bits + rb) >> 16).astype(np.uint16)
                    return np.ascontiguousarray(bf16)
                if arr.dtype == np.float16:
                    x = arr.astype(np.float32)
                    bits = x.view(np.uint32)
                    rb = (0x7FFF + ((bits >> 16) & 1)).astype(np.uint32)
                    bf16 = ((bits + rb) >> 16).astype(np.uint16)
                    return np.ascontiguousarray(bf16)
                raise TypeError(f"Unsupported weight dtype for BF16 backend: {arr.dtype}")

            if _dtype_is_f16(dtype):
                if arr.dtype == np.uint16:
                    return np.ascontiguousarray(arr)
                if arr.dtype == np.float16:
                    return np.ascontiguousarray(arr.view(np.uint16))
                if arr.dtype == np.float32:
                    return np.ascontiguousarray(arr.astype(np.float16).view(np.uint16))
                raise TypeError(f"Unsupported weight dtype for F16 backend: {arr.dtype}")

            return np.ascontiguousarray(arr.astype(np.float32, copy=False))

        def load(handle: llaisysTensor_t, arr: np.ndarray):
            a = to_backend_bits(arr)
            self.lib.tensorLoad(handle, a.ctypes.data_as(ctypes.c_void_p))

        def normalize_name(name: str) -> str:
            return ("model." + name[len("model.model."):]) if name.startswith("model.model.") else name

        lm_head_loaded = False
        st_files = sorted(model_path.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No *.safetensors found in {model_path}")

        for file in st_files:
            data_ = safetensors.safe_open(file, framework="pt", device="cpu")
            for raw_name in data_.keys():
                name = normalize_name(raw_name)
                t = data_.get_tensor(raw_name)
                if t.dtype == torch.bfloat16:
                    arr = t.contiguous().view(torch.uint16).cpu().numpy()
                elif t.dtype == torch.float16:
                    arr = t.contiguous().view(torch.uint16).cpu().numpy()
                elif t.dtype == torch.float32:
                    arr = t.contiguous().cpu().numpy()
                else:
                    arr = t.contiguous().cpu().numpy()

                if name == "model.embed_tokens.weight":
                    load(self.weights.in_embed, arr)
                    continue
                if name in ("lm_head.weight", "model.lm_head.weight"):
                    load(self.weights.out_embed, arr)
                    lm_head_loaded = True
                    continue
                if name == "model.norm.weight":
                    load(self.weights.out_norm_w, arr)
                    continue
                if not name.startswith("model.layers."):
                    continue

                parts = name.split(".")
                if len(parts) < 4:
                    continue
                try:
                    li = int(parts[2])
                except Exception:
                    continue

                suffix = ".".join(parts[3:])
                if suffix == "input_layernorm.weight":
                    load(self.weights.attn_norm_w[li], arr)
                elif suffix == "self_attn.q_proj.weight":
                    load(self.weights.attn_q_w[li], arr)
                elif suffix == "self_attn.q_proj.bias":
                    load(self.weights.attn_q_b[li], arr)
                elif suffix == "self_attn.k_proj.weight":
                    load(self.weights.attn_k_w[li], arr)
                elif suffix == "self_attn.k_proj.bias":
                    load(self.weights.attn_k_b[li], arr)
                elif suffix == "self_attn.v_proj.weight":
                    load(self.weights.attn_v_w[li], arr)
                elif suffix == "self_attn.v_proj.bias":
                    load(self.weights.attn_v_b[li], arr)
                elif suffix == "self_attn.o_proj.weight":
                    load(self.weights.attn_o_w[li], arr)
                elif suffix == "post_attention_layernorm.weight":
                    load(self.weights.mlp_norm_w[li], arr)
                elif suffix == "mlp.gate_proj.weight":
                    load(self.weights.mlp_gate_w[li], arr)
                elif suffix == "mlp.up_proj.weight":
                    load(self.weights.mlp_up_w[li], arr)
                elif suffix == "mlp.down_proj.weight":
                    load(self.weights.mlp_down_w[li], arr)

        if not lm_head_loaded:
            out_ptr = self.lib.tensorGetData(self.weights.out_embed)
            in_ptr = self.lib.tensorGetData(self.weights.in_embed)
            if out_ptr and in_ptr:
                if _dtype_is_bf16(dtype) or _dtype_is_f16(dtype):
                    nbytes = voc * hs * 2
                elif _dtype_is_f32(dtype):
                    nbytes = voc * hs * 4
                else:
                    raise RuntimeError("Unsupported dtype for tied lm_head copy")
                ctypes.memmove(out_ptr, in_ptr, nbytes)

    def __del__(self):
        m = getattr(self, "model", None)
        if m:
            try:
                self.lib.llaisysQwen2ModelDestroy(m)
            except Exception:
                pass
            self.model = None

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: Optional[int] = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if max_new_tokens is None:
            max_new_tokens = 128

        tokens = [int(x) for x in inputs]
        eos = int(self.meta.end_token)

        arr = (ctypes.c_int64 * len(tokens))(*tokens)
        nxt = int(self.lib.llaisysQwen2ModelInfer(self.model, arr, len(tokens)))
        tokens.append(nxt)
        if nxt == eos:
            return tokens

        for _ in range(max_new_tokens - 1):
            last = tokens[-1]
            arr1 = (ctypes.c_int64 * 1)(last)
            nxt = int(self.lib.llaisysQwen2ModelInfer(self.model, arr1, 1))
            tokens.append(nxt)
            if nxt == eos:
                break

        return tokens
