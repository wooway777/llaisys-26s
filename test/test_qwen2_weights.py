import ctypes
import os

import safetensors
import torch

from llaisys.libllaisys import DataType, LIB_LLAISYS
from llaisys.models.qwen2 import Qwen2, expected_weight_shapes


MODEL_PATH = os.environ.get(
    "LLAISYS_MODEL",
    "/home/weibuyang/workspaces/infinitensor-summer2026/models/"
    "DeepSeek-R1-Distill-Qwen-1.5B",
)


def tensor_shape(handle):
    ndim = LIB_LLAISYS.tensorGetNdim(handle)
    shape = (ctypes.c_size_t * ndim)()
    LIB_LLAISYS.tensorGetShape(handle, shape)
    return tuple(shape)


def first_u16_values(handle, count):
    data = LIB_LLAISYS.tensorGetData(handle)
    values = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint16))
    return [values[index] for index in range(count)]


def main():
    model = Qwen2(MODEL_PATH)
    expected = expected_weight_shapes(model.meta)

    assert model.loaded_weight_count == 339
    assert len(expected) == 339

    for name, shape in expected.items():
        handle = model._weight_handle(name)
        assert handle
        assert tensor_shape(handle) == shape
        assert DataType(LIB_LLAISYS.tensorGetDataType(handle)) == model.meta.dtype

    samples = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.27.mlp.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]

    weight_file = os.path.join(MODEL_PATH, "model.safetensors")
    with safetensors.safe_open(
        weight_file,
        framework="pt",
        device="cpu",
    ) as weights:
        for name in samples:
            source = weights.get_tensor(name)
            source_bits = source.view(torch.uint16).reshape(-1)
            count = min(16, source_bits.numel())
            expected_bits = source_bits[:count].tolist()
            actual_bits = first_u16_values(
                model._weight_handle(name), count
            )
            assert actual_bits == expected_bits, name

    model.close()
    print("Qwen2 weight loading test passed: 339 tensors")


if __name__ == "__main__":
    main()
