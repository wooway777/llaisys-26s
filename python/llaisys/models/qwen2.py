import ctypes
import json
from pathlib import Path

import numpy as np

from ..libllaisys import LIB_LLAISYS, LlaisysQwen2Meta
from ..libllaisys import DeviceType, DataType, MemcpyKind
from ..runtime import RuntimeAPI
from ..tensor import Tensor

# Map safetensors dtype strings to LLAISYS DataType.
_ST_DTYPE = {
    "BF16": DataType.BF16,
    "F16": DataType.F16,
    "F32": DataType.F32,
    "F64": DataType.F64,
    "I64": DataType.I64,
    "I32": DataType.I32,
    "I16": DataType.I16,
    "I8": DataType.I8,
    "U8": DataType.U8,
    "BOOL": DataType.BOOL,
}


class Qwen2:
    """Qwen2-style causal LM (DeepSeek-R1-Distill-Qwen-1.5B) running on the
    LLAISYS C++ backend. The forward pass and KV cache live in C++; this class
    only loads weights and drives generation / sampling."""

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU, device_id: int = 0):
        model_path = Path(model_path)
        config = json.loads((model_path / "config.json").read_text())

        hs = int(config["hidden_size"])
        nh = int(config["num_attention_heads"])
        nkvh = int(config["num_key_value_heads"])
        dh = int(config.get("head_dim", hs // nh))
        meta = LlaisysQwen2Meta()
        meta.dtype = int(DataType.BF16)
        meta.nlayer = int(config["num_hidden_layers"])
        meta.hs = hs
        meta.nh = nh
        meta.nkvh = nkvh
        meta.dh = dh
        meta.di = int(config["intermediate_size"])
        meta.maxseq = 4096
        meta.voc = int(config["vocab_size"])
        meta.epsilon = float(config["rms_norm_eps"])
        meta.theta = float(config.get("rope_theta", 10000.0))
        eos = config.get("eos_token_id", 151643)
        meta.end_token = int(eos if not isinstance(eos, list) else eos[0])

        self.meta = meta
        self.end_token = meta.end_token
        self.voc = meta.voc
        self.device = device
        self.device_id = device_id
        self._nlayer = meta.nlayer

        self._handle = LIB_LLAISYS.llaisysQwen2ModelCreate(
            ctypes.byref(meta), int(device), int(device_id)
        )
        if not self._handle:
            raise RuntimeError("Failed to create Qwen2 model")

        # Keep references to weight tensors so the underlying storage is not
        # freed before the C++ model has bound them (it holds shared_ptr copies).
        self._weights = []
        self._load_weights(model_path)

    # ---- weight loading ----
    def _load_weights(self, model_path):
        for st_file in sorted(model_path.glob("*.safetensors")):
            with open(st_file, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
                data_start = 8 + n
                for name, info in header.items():
                    if name == "__metadata__":
                        continue
                    if info.get("dtype") not in _ST_DTYPE:
                        continue
                    start, end = info["data_offsets"]
                    f.seek(data_start + start)
                    raw = f.read(end - start)
                    self._load_one(name, info, raw)

    def _load_one(self, name, info, raw):
        dtype = _ST_DTYPE[info["dtype"]]
        shape = [int(s) for s in info["shape"]]
        t = Tensor(shape, dtype=dtype, device=self.device, device_id=self.device_id)
        LIB_LLAISYS.tensorLoad(t.lib_tensor(), ctypes.c_char_p(raw))
        LIB_LLAISYS.llaisysQwen2ModelLoadWeight(
            self._handle, name.encode("utf-8"), t.lib_tensor()
        )
        self._weights.append(t)

    # ---- inference ----
    def _reset(self):
        LIB_LLAISYS.llaisysQwen2ModelReset(self._handle)

    def _infer(self, token_ids):
        arr = (ctypes.c_int64 * len(token_ids))(*token_ids)
        return int(LIB_LLAISYS.llaisysQwen2ModelInfer(self._handle, arr, len(token_ids)))

    def _forward(self, token_ids):
        arr = (ctypes.c_int64 * len(token_ids))(*token_ids)
        return LIB_LLAISYS.llaisysQwen2ModelForward(self._handle, arr, len(token_ids))

    def _logits_to_float(self, logits_handle):
        # logits is [1, voc] in the model dtype (BF16). On a non-CPU device the
        # tensor data lives in device memory, so it must be copied back with the
        # runtime memcpy before it can be read from Python.
        ptr = LIB_LLAISYS.tensorGetData(logits_handle)
        nbytes = self.voc * 2  # bf16 = 2 bytes
        kind = MemcpyKind.H2H if self.device == DeviceType.CPU else MemcpyKind.D2H
        raw = (ctypes.c_uint8 * nbytes)()
        RuntimeAPI(self.device).memcpy_sync(raw, ptr, nbytes, kind)
        LIB_LLAISYS.tensorDestroy(logits_handle)
        u = np.frombuffer(raw, dtype=np.uint16)
        # bf16 is the high 16 bits of fp32
        return np.frombuffer(
            (u.astype(np.uint32) << 16).tobytes(), dtype=np.float32
        ).copy()

    def _sample(self, token_ids, top_k, top_p, temperature):
        logits = self._logits_to_float(self._forward(token_ids))
        logits = logits.astype(np.float32)
        if temperature != 1.0 and temperature > 0:
            logits = logits / temperature
        # top-k
        if top_k is not None and 0 < top_k < logits.shape[0]:
            kth = np.partition(logits, -top_k)[-top_k]
            logits = np.where(logits < kth, -np.inf, logits)
        # softmax
        m = logits.max()
        e = np.exp(logits - m)
        p = e / e.sum()
        # top-p (nucleus)
        if top_p is not None and top_p < 1.0:
            order = np.argsort(p)[::-1]
            csum = np.cumsum(p[order])
            cutoff = int(np.searchsorted(csum, top_p)) + 1
            keep = order[:cutoff]
            mask = np.zeros_like(p)
            mask[keep] = 1.0
            p = p * mask
            p = p / p.sum()
        return int(np.random.choice(p.shape[0], p=p))

    def generate(
        self,
        inputs,
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if max_new_tokens is None:
            max_new_tokens = 256
        greedy = top_k is None or top_k == 1
        self._reset()
        tokens = list(inputs)

        def step(ids):
            if greedy:
                return self._infer(ids)
            return self._sample(ids, top_k, top_p, temperature)

        nxt = step(tokens)  # prefill
        n = 0
        while n < max_new_tokens:
            tokens.append(nxt)
            n += 1
            if nxt == self.end_token:
                break
            nxt = step([nxt])  # decode
        return tokens

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(handle)
            self._handle = None
