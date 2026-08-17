from typing import Sequence
from ..libllaisys import LIB_LLAISYS, DeviceType, DataType
from ..libllaisys import LlaisysQwen2Meta, LlaisysQwen2Weights
from ..tensor import Tensor
from ..runtime import RuntimeAPI

from pathlib import Path
import safetensors
import numpy as np
import torch
from ctypes import c_int, c_int64, c_size_t, c_void_p, POINTER, byref


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)

        # Read model config from config.json
        import json
        config_path = model_path / "config.json"
        with open(config_path, "r") as f:
            config = json.load(f)

        # Extract model parameters from config
        nlayer = config["num_hidden_layers"]
        hs = config["hidden_size"]
        nh = config["num_attention_heads"]
        nkvh = config.get("num_key_value_heads", nh)
        dh = hs // nh  # head dimension
        di = config["intermediate_size"]
        maxseq = config["max_position_embeddings"]
        voc = config["vocab_size"]
        epsilon = config.get("rms_norm_eps", 1e-6)
        theta = config.get("rope_theta", 10000.0)
        end_token = config.get("eos_token_id", 151645)

        # Determine dtype from the model files
        # DeepSeek-R1-Distill-Qwen-1.5B uses bfloat16
        dtype = DataType.BF16

        # Create the model meta
        meta = LlaisysQwen2Meta()
        meta.dtype = dtype
        meta.nlayer = nlayer
        meta.hs = hs
        meta.nh = nh
        meta.nkvh = nkvh
        meta.dh = dh
        meta.di = di
        meta.maxseq = maxseq
        meta.voc = voc
        meta.epsilon = epsilon
        meta.theta = theta
        meta.end_token = end_token

        # Create the C model
        device_ids = (c_int * 1)(0)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            byref(meta), device, device_ids, c_int(1)
        )

        # Get the weights pointer
        weights_ptr = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
        self._weights = weights_ptr.contents

        # Store config for later use
        self._config = {
            "nlayer": nlayer, "hs": hs, "nh": nh, "nkvh": nkvh,
            "dh": dh, "di": di, "maxseq": maxseq, "voc": voc,
            "epsilon": epsilon, "theta": theta, "end_token": end_token,
        }
        self._dtype = dtype
        self._device = device

        # Load model weights from safetensors files
        self._load_weights(model_path)

    def _load_weight_to_tensor(self, tensor_lib, data_np):
        """Load numpy array data into a llaisys Tensor."""
        # Ensure the data is contiguous
        data_np = np.ascontiguousarray(data_np)

        # Convert to the target dtype if needed
        if self._dtype == DataType.F16:
            data_np = data_np.astype(np.float16)
        elif self._dtype == DataType.F32:
            data_np = data_np.astype(np.float32)

        # Load data into the tensor using memcpy
        api = RuntimeAPI(self._device)
        bytes_ = data_np.nbytes
        # Copy from CPU (numpy) to the tensor's device
        kind = DeviceType.CPU  # H2H for CPU, will be H2D for GPU
        api.memcpy_sync(
            tensor_lib.data_ptr(),
            data_np.ctypes.data,
            bytes_,
            kind,
        )

    def _load_weights(self, model_path):
        """Load all model weights from safetensors files."""
        nlayer = self._config["nlayer"]

        # First pass: collect all weight data
        weight_data = {}
        for file in sorted(model_path.glob("*.safetensors")):
            with safetensors.safe_open(file, framework="pt", device="cpu") as data_:
                for name_ in data_.keys():
                    pt_tensor = data_.get_tensor(name_)
                    if pt_tensor.dtype == torch.bfloat16:
                        arr = pt_tensor.view(torch.uint16).cpu().numpy()
                    else:
                        arr = pt_tensor.cpu().numpy()
                    weight_data[name_] = arr

        # Helper to create a tensor and load data
        def make_tensor(data, dtype=None):
            if dtype is None:
                dtype = self._dtype
            t = Tensor(data.shape, dtype=dtype, device=self._device)
            self._load_weight_to_tensor(t, data)
            return t

        # Load embedding weights
        embed_data = weight_data["model.embed_tokens.weight"]
        self._in_embed = make_tensor(embed_data)
        self._weights.in_embed = self._in_embed.lib_tensor()

        # Load final norm weight
        norm_data = weight_data["model.norm.weight"]
        self._out_norm_w = make_tensor(norm_data)
        self._weights.out_norm_w = self._out_norm_w.lib_tensor()

        # Load LM head (output projection) - may be tied to embedding
        if "lm_head.weight" in weight_data:
            lm_head_data = weight_data["lm_head.weight"]
            self._out_embed = make_tensor(lm_head_data)
        else:
            self._out_embed = self._in_embed  # tied weights
        self._weights.out_embed = self._out_embed.lib_tensor()

        # Load per-layer weights
        # Keep references to prevent garbage collection
        self._layer_weights = []

        for i in range(nlayer):
            prefix = f"model.layers.{i}"
            layer_w = {}

            # Attention norm
            data = weight_data[f"{prefix}.input_layernorm.weight"]
            layer_w['attn_norm_w'] = make_tensor(data)

            # Q projection
            data = weight_data[f"{prefix}.self_attn.q_proj.weight"]
            layer_w['attn_q_w'] = make_tensor(data)
            if f"{prefix}.self_attn.q_proj.bias" in weight_data:
                data = weight_data[f"{prefix}.self_attn.q_proj.bias"]
                layer_w['attn_q_b'] = make_tensor(data)
            else:
                layer_w['attn_q_b'] = None

            # K projection
            data = weight_data[f"{prefix}.self_attn.k_proj.weight"]
            layer_w['attn_k_w'] = make_tensor(data)
            if f"{prefix}.self_attn.k_proj.bias" in weight_data:
                data = weight_data[f"{prefix}.self_attn.k_proj.bias"]
                layer_w['attn_k_b'] = make_tensor(data)
            else:
                layer_w['attn_k_b'] = None

            # V projection
            data = weight_data[f"{prefix}.self_attn.v_proj.weight"]
            layer_w['attn_v_w'] = make_tensor(data)
            if f"{prefix}.self_attn.v_proj.bias" in weight_data:
                data = weight_data[f"{prefix}.self_attn.v_proj.bias"]
                layer_w['attn_v_b'] = make_tensor(data)
            else:
                layer_w['attn_v_b'] = None

            # O projection
            data = weight_data[f"{prefix}.self_attn.o_proj.weight"]
            layer_w['attn_o_w'] = make_tensor(data)

            # MLP norm
            data = weight_data[f"{prefix}.post_attention_layernorm.weight"]
            layer_w['mlp_norm_w'] = make_tensor(data)

            # MLP gate
            data = weight_data[f"{prefix}.mlp.gate_proj.weight"]
            layer_w['mlp_gate_w'] = make_tensor(data)

            # MLP up
            data = weight_data[f"{prefix}.mlp.up_proj.weight"]
            layer_w['mlp_up_w'] = make_tensor(data)

            # MLP down
            data = weight_data[f"{prefix}.mlp.down_proj.weight"]
            layer_w['mlp_down_w'] = make_tensor(data)

            self._layer_weights.append(layer_w)

        # Set the weight pointers in the C struct using ctypes arrays
        TensorHandle = c_void_p  # llaisysTensor_t is c_void_p

        attn_norm_w_arr = (TensorHandle * nlayer)()
        attn_q_w_arr = (TensorHandle * nlayer)()
        attn_q_b_arr = (TensorHandle * nlayer)()
        attn_k_w_arr = (TensorHandle * nlayer)()
        attn_k_b_arr = (TensorHandle * nlayer)()
        attn_v_w_arr = (TensorHandle * nlayer)()
        attn_v_b_arr = (TensorHandle * nlayer)()
        attn_o_w_arr = (TensorHandle * nlayer)()
        mlp_norm_w_arr = (TensorHandle * nlayer)()
        mlp_gate_w_arr = (TensorHandle * nlayer)()
        mlp_up_w_arr = (TensorHandle * nlayer)()
        mlp_down_w_arr = (TensorHandle * nlayer)()

        for i in range(nlayer):
            lw = self._layer_weights[i]
            attn_norm_w_arr[i] = lw['attn_norm_w'].lib_tensor()
            attn_q_w_arr[i] = lw['attn_q_w'].lib_tensor()
            attn_q_b_arr[i] = lw['attn_q_b'].lib_tensor() if lw['attn_q_b'] else None
            attn_k_w_arr[i] = lw['attn_k_w'].lib_tensor()
            attn_k_b_arr[i] = lw['attn_k_b'].lib_tensor() if lw['attn_k_b'] else None
            attn_v_w_arr[i] = lw['attn_v_w'].lib_tensor()
            attn_v_b_arr[i] = lw['attn_v_b'].lib_tensor() if lw['attn_v_b'] else None
            attn_o_w_arr[i] = lw['attn_o_w'].lib_tensor()
            mlp_norm_w_arr[i] = lw['mlp_norm_w'].lib_tensor()
            mlp_gate_w_arr[i] = lw['mlp_gate_w'].lib_tensor()
            mlp_up_w_arr[i] = lw['mlp_up_w'].lib_tensor()
            mlp_down_w_arr[i] = lw['mlp_down_w'].lib_tensor()

        self._weights.attn_norm_w = attn_norm_w_arr
        self._weights.attn_q_w = attn_q_w_arr
        self._weights.attn_q_b = attn_q_b_arr
        self._weights.attn_k_w = attn_k_w_arr
        self._weights.attn_k_b = attn_k_b_arr
        self._weights.attn_v_w = attn_v_w_arr
        self._weights.attn_v_b = attn_v_b_arr
        self._weights.attn_o_w = attn_o_w_arr
        self._weights.mlp_norm_w = mlp_norm_w_arr
        self._weights.mlp_gate_w = mlp_gate_w_arr
        self._weights.mlp_up_w = mlp_up_w_arr
        self._weights.mlp_down_w = mlp_down_w_arr

        # Keep references to prevent garbage collection
        self._weight_arrays = {
            'attn_norm_w': attn_norm_w_arr,
            'attn_q_w': attn_q_w_arr,
            'attn_q_b': attn_q_b_arr,
            'attn_k_w': attn_k_w_arr,
            'attn_k_b': attn_k_b_arr,
            'attn_v_w': attn_v_w_arr,
            'attn_v_b': attn_v_b_arr,
            'attn_o_w': attn_o_w_arr,
            'mlp_norm_w': mlp_norm_w_arr,
            'mlp_gate_w': mlp_gate_w_arr,
            'mlp_up_w': mlp_up_w_arr,
            'mlp_down_w': mlp_down_w_arr,
        }

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if max_new_tokens is None:
            max_new_tokens = 128

        end_token = self._config["end_token"]

        # Reset KV cache for new generation
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

        # Convert inputs to ctypes array
        tokens = list(inputs)

        # Process the initial prompt (prefill)
        n = len(tokens)
        token_ids = (c_int64 * n)(*tokens)
        next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
            self._model, token_ids, c_size_t(n)
        )
        tokens.append(int(next_token))

        # Auto-regressive generation (decode)
        for _ in range(max_new_tokens - 1):
            if next_token == end_token:
                break

            # Process one token at a time
            token_ids = (c_int64 * 1)(next_token)
            next_token = LIB_LLAISYS.llaisysQwen2ModelInfer(
                self._model, token_ids, c_size_t(1)
            )
            tokens.append(int(next_token))

        return tokens

    def __del__(self):
        if hasattr(self, "_model") and self._model is not None:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None
