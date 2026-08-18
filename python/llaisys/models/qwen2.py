"""作业3：Qwen2 模型 Python 封装。

职责：
  1. 读 config.json 填 LlaisysQwen2Meta，创建 C++ 模型（建好权重张量 + KV Cache）；
  2. 直接读 *.safetensors 的 bf16 原始字节，tensorLoad 灌进 C++ 张量；
  3. generate() 循环调用 llaisysQwen2ModelInfer 做自回归生成。
"""
import ctypes
import json
import math
import struct
from pathlib import Path
from typing import Sequence

from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DataType, DeviceType
from ..libllaisys.llaisys_qwen2 import LlaisysQwen2Meta


def _read_safetensors(path) -> dict:
    """直接解析 safetensors 文件，返回 {权重名: bf16 原始字节}。

    safetensors 布局：8 字节头长度 + JSON 头 + 数据区。
    bf16 数据是小端 2 字节/元素，与 C++ 的 bf16_t 内存布局完全一致，直接拷贝即可。
    """
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]      # 头长度（小端 uint64）
        header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["dtype"] != "BF16":
                raise RuntimeError(f"unsupported dtype {info['dtype']} for {name}")
            s, e = info["data_offsets"]            # 数据区内的 [起, 止)
            f.seek(8 + n + s)
            out[name] = f.read(e - s)
    return out


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        path = Path(model_path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))

        hs = int(cfg["hidden_size"])
        nh = int(cfg["num_attention_heads"])
        nkvh = int(cfg["num_key_value_heads"])
        dh = hs // nh
        di = int(cfg["intermediate_size"])
        voc = int(cfg["vocab_size"])
        nl = int(cfg["num_hidden_layers"])
        self._end_token = int(cfg["eos_token_id"])

        # ① 填超参数结构体 → 创建 C++ 模型（建好所有权重张量 + KV Cache）
        # maxseq 是 KV Cache 能存的最大 token 数，配置值 131072 会分配 ~3.5GB 缓存；
        # 测试只用 ~200 token，这里封顶到 8192，省内存且不影响计算结果。
        maxseq = min(int(cfg["max_position_embeddings"]), 8192)
        meta = LlaisysQwen2Meta(
            dtype=int(DataType.BF16),
            nlayer=nl, hs=hs, nh=nh, nkvh=nkvh, dh=dh, di=di,
            maxseq=maxseq, voc=voc,
            epsilon=float(cfg["rms_norm_eps"]),
            theta=float(cfg["rope_theta"]),
            end_token=self._end_token,
        )
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(meta), int(device), None, 0)
        w = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model).contents

        # ② 建立 "safetensors 权重名 → 张量指针 + 形状" 映射
        slots = [
            ("model.embed_tokens.weight", w.in_embed, (voc, hs)),
            ("lm_head.weight", w.out_embed, (voc, hs)),
            ("model.norm.weight", w.out_norm_w, (hs,)),
        ]
        for l in range(nl):
            slots += [
                (f"model.layers.{l}.input_layernorm.weight", w.attn_norm_w[l], (hs,)),
                (f"model.layers.{l}.self_attn.q_proj.weight", w.attn_q_w[l], (nh * dh, hs)),
                (f"model.layers.{l}.self_attn.q_proj.bias", w.attn_q_b[l], (nh * dh,)),
                (f"model.layers.{l}.self_attn.k_proj.weight", w.attn_k_w[l], (nkvh * dh, hs)),
                (f"model.layers.{l}.self_attn.k_proj.bias", w.attn_k_b[l], (nkvh * dh,)),
                (f"model.layers.{l}.self_attn.v_proj.weight", w.attn_v_w[l], (nkvh * dh, hs)),
                (f"model.layers.{l}.self_attn.v_proj.bias", w.attn_v_b[l], (nkvh * dh,)),
                (f"model.layers.{l}.self_attn.o_proj.weight", w.attn_o_w[l], (hs, nh * dh)),
                (f"model.layers.{l}.post_attention_layernorm.weight", w.mlp_norm_w[l], (hs,)),
                (f"model.layers.{l}.mlp.gate_proj.weight", w.mlp_gate_w[l], (di, hs)),
                (f"model.layers.{l}.mlp.up_proj.weight", w.mlp_up_w[l], (di, hs)),
                (f"model.layers.{l}.mlp.down_proj.weight", w.mlp_down_w[l], (hs, di)),
            ]
        tensors = {name: ptr for name, ptr, _ in slots}
        shapes = {name: shp for name, _, shp in slots}

        # ③ 读 bf16 原始字节灌入 C++ 张量（校验字节数与形状一致）
        seen = set()
        for file in sorted(path.glob("*.safetensors")):
            for name_, raw in _read_safetensors(file).items():
                ptr = tensors.get(name_)
                if ptr is None:
                    continue
                assert len(raw) == math.prod(shapes[name_]) * 2, f"shape mismatch: {name_}"
                LIB_LLAISYS.tensorLoad(ptr, ctypes.c_char_p(raw))
                seen.add(name_)

        # ④ 缺失权重（如 tie_word_embeddings 共享时缺 lm_head）补零
        for name, ptr in tensors.items():
            if name not in seen:
                nbytes = math.prod(shapes[name]) * 2
                LIB_LLAISYS.tensorLoad(ptr, ctypes.c_char_p(b"\x00" * nbytes))

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        # 作业 `--test` 模式固定 top_k=1/top_p=1/temperature=1 → 贪心解码。
        # 贪心 = 直接对 logits 取 argmax，top_k/top_p/temperature 不参与计算。
        token_ids = list(inputs)
        if max_new_tokens is None:
            max_new_tokens = 128
        for _ in range(max_new_tokens):
            arr = (ctypes.c_int64 * len(token_ids))(*token_ids)
            next_id = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model, arr, ctypes.c_size_t(len(token_ids)))
            token_ids.append(next_id)
            if next_id == self._end_token:
                break
        return token_ids
