from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
from ctypes import byref, c_int, c_int64, c_void_p

import safetensors

from ..libllaisys import (
    LIB_LLAISYS,
    DataType,
    DeviceType,
    LlaisysQwen2Meta,
)


@dataclass(frozen=True)
class Qwen2Meta:
    dtype: DataType
    nlayer: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_sequence_length: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    end_token: int


def load_qwen2_meta(model_path: Path) -> Qwen2Meta:
    config_path = model_path / "config.json"

    if not config_path.is_file():
        raise FileNotFoundError(f"Missing Qwen2 config: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    dtype_map = {
        "float32": DataType.F32,
        "float16": DataType.F16,
        "bfloat16": DataType.BF16,
    }

    dtype_name = str(config["torch_dtype"]).lower()
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported model dtype: {dtype_name}")

    hidden_size = int(config["hidden_size"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config["num_key_value_heads"])

    if num_heads <= 0 or hidden_size % num_heads != 0:
        raise ValueError(
            "hidden_size must be divisible by num_attention_heads"
        )

    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            "num_attention_heads must be divisible by num_key_value_heads"
        )

    eos_token = config["eos_token_id"]
    if isinstance(eos_token, list):
        if not eos_token:
            raise ValueError("eos_token_id list must not be empty")
        eos_token = eos_token[0]

    return Qwen2Meta(
        dtype=dtype_map[dtype_name],
        nlayer=int(config["num_hidden_layers"]),
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=hidden_size // num_heads,
        intermediate_size=int(config["intermediate_size"]),
        max_sequence_length=int(config["max_position_embeddings"]),
        vocab_size=int(config["vocab_size"]),
        rms_norm_eps=float(config["rms_norm_eps"]),
        rope_theta=float(config["rope_theta"]),
        end_token=int(eos_token),
    )


def expected_weight_shapes(
    meta: Qwen2Meta,
) -> dict[str, tuple[int, ...]]:
    hidden_size = meta.hidden_size
    q_size = meta.num_heads * meta.head_dim
    kv_size = meta.num_kv_heads * meta.head_dim
    intermediate_size = meta.intermediate_size

    expected = {
        "model.embed_tokens.weight": (
            meta.vocab_size,
            hidden_size,
        ),
        "model.norm.weight": (hidden_size,),
        "lm_head.weight": (
            meta.vocab_size,
            hidden_size,
        ),
    }

    for layer in range(meta.nlayer):
        prefix = f"model.layers.{layer}"

        expected.update(
            {
                f"{prefix}.input_layernorm.weight": (
                    hidden_size,
                ),
                f"{prefix}.post_attention_layernorm.weight": (
                    hidden_size,
                ),
                f"{prefix}.self_attn.q_proj.weight": (
                    q_size,
                    hidden_size,
                ),
                f"{prefix}.self_attn.q_proj.bias": (
                    q_size,
                ),
                f"{prefix}.self_attn.k_proj.weight": (
                    kv_size,
                    hidden_size,
                ),
                f"{prefix}.self_attn.k_proj.bias": (
                    kv_size,
                ),
                f"{prefix}.self_attn.v_proj.weight": (
                    kv_size,
                    hidden_size,
                ),
                f"{prefix}.self_attn.v_proj.bias": (
                    kv_size,
                ),
                f"{prefix}.self_attn.o_proj.weight": (
                    hidden_size,
                    q_size,
                ),
                f"{prefix}.mlp.gate_proj.weight": (
                    intermediate_size,
                    hidden_size,
                ),
                f"{prefix}.mlp.up_proj.weight": (
                    intermediate_size,
                    hidden_size,
                ),
                f"{prefix}.mlp.down_proj.weight": (
                    hidden_size,
                    intermediate_size,
                ),
            }
        )

    return expected


def inspect_weight_metadata(
    model_path: Path,
) -> dict[str, tuple[tuple[int, ...], str]]:
    weight_files = sorted(model_path.glob("*.safetensors"))

    if not weight_files:
        raise FileNotFoundError(
            f"No safetensors files found in {model_path}"
        )

    metadata = {}

    for weight_file in weight_files:
        with safetensors.safe_open(
            weight_file,
            framework="numpy",
            device="cpu",
        ) as weights:
            for name in weights.keys():
                if name in metadata:
                    raise ValueError(f"Duplicate weight: {name}")

                tensor_slice = weights.get_slice(name)

                metadata[name] = (
                    tuple(tensor_slice.get_shape()),
                    tensor_slice.get_dtype(),
                )

    return metadata


def validate_weight_metadata(
    meta: Qwen2Meta,
    metadata: dict[str, tuple[tuple[int, ...], str]],
) -> None:
    expected = expected_weight_shapes(meta)

    missing = sorted(set(expected) - set(metadata))
    unexpected = sorted(set(metadata) - set(expected))

    wrong_shapes = [
        (name, metadata[name][0], expected_shape)
        for name, expected_shape in expected.items()
        if name in metadata and metadata[name][0] != expected_shape
    ]

    dtype_names = {
        DataType.F32: "F32",
        DataType.F16: "F16",
        DataType.BF16: "BF16",
    }
    expected_dtype = dtype_names[meta.dtype]

    wrong_dtypes = [
        (name, dtype)
        for name, (_, dtype) in metadata.items()
        if dtype != expected_dtype
    ]

    errors = []

    if missing:
        errors.append(
            f"Missing weights ({len(missing)}): {missing[:8]}"
        )

    if unexpected:
        errors.append(
            f"Unexpected weights ({len(unexpected)}): "
            f"{unexpected[:8]}"
        )

    if wrong_shapes:
        errors.append(
            f"Wrong shapes ({len(wrong_shapes)}): "
            f"{wrong_shapes[:8]}"
        )

    if wrong_dtypes:
        errors.append(
            f"Wrong dtypes ({len(wrong_dtypes)}): "
            f"{wrong_dtypes[:8]}"
        )

    if errors:
        raise ValueError("\n".join(errors))


class Qwen2:
    def __init__(
        self,
        model_path: str,
        device: DeviceType = DeviceType.CPU,
    ):
        self.model_path = Path(model_path).expanduser().resolve()

        if not self.model_path.is_dir():
            raise NotADirectoryError(
                f"Invalid model directory: {self.model_path}"
            )

        self.device = device
        self.meta = load_qwen2_meta(self.model_path)
        self.weight_metadata = inspect_weight_metadata(
            self.model_path
        )

        validate_weight_metadata(
            self.meta,
            self.weight_metadata,
        )

        self._c_meta = LlaisysQwen2Meta(
            int(self.meta.dtype),
            self.meta.nlayer,
            self.meta.hidden_size,
            self.meta.num_heads,
            self.meta.num_kv_heads,
            self.meta.head_dim,
            self.meta.intermediate_size,
            self.meta.max_sequence_length,
            self.meta.vocab_size,
            self.meta.rms_norm_eps,
            self.meta.rope_theta,
            self.meta.end_token,
        )

        device_ids = (c_int * 1)(0)

        self._handle = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(self._c_meta),
            int(self.device),
            device_ids,
            1,
        )

        if not self._handle:
            raise RuntimeError(
                "Failed to create Qwen2 backend model"
            )

        self._weights_pointer = (
            LIB_LLAISYS.llaisysQwen2ModelWeights(
                self._handle
            )
        )
        if not self._weights_pointer:
            raise RuntimeError(
                "Failed to get Qwen2 backend weights"
            )

        self._weights = self._weights_pointer.contents
        self._load_weights()

    def _weight_handle(self, name: str):
        global_weights = {
            "model.embed_tokens.weight": "in_embed",
            "model.norm.weight": "out_norm_w",
            "lm_head.weight": "out_embed",
        }

        global_attribute = global_weights.get(name)
        if global_attribute is not None:
            return getattr(
                self._weights,
                global_attribute,
            )

        parts = name.split(".")
        if (
            len(parts) < 5
            or parts[0] != "model"
            or parts[1] != "layers"
        ):
            raise KeyError(f"Unsupported Qwen2 weight: {name}")

        try:
            layer = int(parts[2])
        except ValueError as error:
            raise KeyError(
                f"Invalid Qwen2 layer in weight: {name}"
            ) from error

        if not 0 <= layer < self.meta.nlayer:
            raise KeyError(
                f"Qwen2 layer is out of range: {name}"
            )

        suffix = ".".join(parts[3:])
        layer_weights = {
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

        attribute = layer_weights.get(suffix)
        if attribute is None:
            raise KeyError(f"Unsupported Qwen2 weight: {name}")

        return getattr(self._weights, attribute)[layer]

    def _load_weights(self):
        loaded = 0

        for weight_file in sorted(
            self.model_path.glob("*.safetensors")
        ):
            with safetensors.safe_open(
                weight_file,
                framework="pt",
                device="cpu",
            ) as weights:
                for name in weights.keys():
                    source = weights.get_tensor(name)
                    if not source.is_contiguous():
                        source = source.contiguous()

                    destination = self._weight_handle(name)
                    LIB_LLAISYS.tensorLoad(
                        destination,
                        c_void_p(source.data_ptr()),
                    )
                    loaded += 1

        if loaded != len(self.weight_metadata):
            raise RuntimeError(
                "Qwen2 weight loading count mismatch: "
                f"loaded={loaded}, "
                f"expected={len(self.weight_metadata)}"
            )

        self.loaded_weight_count = loaded

    def close(self):
        handle = getattr(self, "_handle", None)

        if handle:
            self._weights = None
            self._weights_pointer = None
            LIB_LLAISYS.llaisysQwen2ModelDestroy(handle)
            self._handle = None

    def __del__(self):
        self.close()

    def generate(
        self,
        token_ids: Sequence[int],
        max_new_tokens: int | None = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if not getattr(self, "_handle", None):
            raise RuntimeError("Qwen2 model is closed")

        output = [int(token) for token in token_ids]
        if not output:
            raise ValueError("Qwen2 requires at least one input token")

        if max_new_tokens is None:
            max_new_tokens = 128
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must not be negative")
        if max_new_tokens == 0:
            return output

        current_tokens = output

        for _ in range(max_new_tokens):
            token_buffer = (c_int64 * len(current_tokens))(
                *current_tokens
            )
            next_token = int(
                LIB_LLAISYS.llaisysQwen2ModelInfer(
                    self._handle,
                    token_buffer,
                    len(current_tokens),
                )
            )
            if next_token < 0:
                raise RuntimeError("Qwen2 backend inference failed")
            output.append(next_token)

            if next_token == self.meta.end_token:
                break

            current_tokens = [next_token]

        return output
