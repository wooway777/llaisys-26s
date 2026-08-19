import numpy as np
import safetensors
from pathlib import Path
from ..libllaisys import _qwen2 as lib
from ..libllaisys import libllaisys
import ctypes

class Qwen2:
    def __init__(self, model_path, device_type=0, device_id=0):
        self.model_path = Path(model_path)
        self.device_type = device_type
        
        self.meta = lib.LlaisysQwen2Meta()
        self.meta.dtype = 0  # LLAISYS_DTYPE_F32
        self.meta.nlayer = 24
        self.meta.hs = 1536
        self.meta.nh = 12
        self.meta.nkvh = 12
        self.meta.dh = 128
        self.meta.di = 8960
        self.meta.maxseq = 32768
        self.meta.voc = 151936
        self.meta.epsilon = 1e-6
        self.meta.theta = 10000.0
        self.meta.end_token = 151643
        
        device_ids = (ctypes.c_int32 * 1)(device_id)
        self.model_ptr = lib.llaisysQwen2ModelCreate(
            ctypes.pointer(self.meta), 
            device_type, 
            device_ids, 
            1
        )
        self.weights_ptr = lib.llaisysQwen2ModelWeights(self.model_ptr)
        self._load_weights()
    
    def _load_weights(self):
        files = sorted(self.model_path.glob("*.safetensors"))
        tensors = {}
        for f in files:
            tensors.update(safetensors.safe_open(f, framework="np").items())
        
        w = self.weights_ptr.contents
        
        def copy_to_tensor(c_tensor_ptr, np_data):
            if c_tensor_ptr is None or np_data is None:
                return
            np_data = np.ascontiguousarray(np_data.astype(np.float32))
            libllaisys.tensorLoad(c_tensor_ptr, np_data.ctypes.data)
        
        copy_to_tensor(w.in_embed, tensors.get("model.embed_tokens.weight"))
        copy_to_tensor(w.out_embed, tensors.get("lm_head.weight"))
        copy_to_tensor(w.out_norm_w, tensors.get("model.norm.weight").reshape(1, -1))
        
        for l in range(self.meta.nlayer):
            prefix = f"model.layers.{l}"
            # Attention
            copy_to_tensor(w.attn_norm_w[l], tensors.get(f"{prefix}.input_layernorm.weight").reshape(1, -1))
            copy_to_tensor(w.attn_q_w[l], tensors.get(f"{prefix}.self_attn.q_proj.weight"))
            copy_to_tensor(w.attn_q_b[l], tensors.get(f"{prefix}.self_attn.q_proj.bias", None))
            copy_to_tensor(w.attn_k_w[l], tensors.get(f"{prefix}.self_attn.k_proj.weight"))
            copy_to_tensor(w.attn_k_b[l], tensors.get(f"{prefix}.self_attn.k_proj.bias", None))
            copy_to_tensor(w.attn_v_w[l], tensors.get(f"{prefix}.self_attn.v_proj.weight"))
            copy_to_tensor(w.attn_v_b[l], tensors.get(f"{prefix}.self_attn.v_proj.bias", None))
            copy_to_tensor(w.attn_o_w[l], tensors.get(f"{prefix}.self_attn.o_proj.weight"))
            # MLP
            copy_to_tensor(w.mlp_norm_w[l], tensors.get(f"{prefix}.post_attention_layernorm.weight").reshape(1, -1))
            copy_to_tensor(w.mlp_gate_w[l], tensors.get(f"{prefix}.mlp.gate_proj.weight"))
            copy_to_tensor(w.mlp_up_w[l], tensors.get(f"{prefix}.mlp.up_proj.weight"))
            copy_to_tensor(w.mlp_down_w[l], tensors.get(f"{prefix}.mlp.down_proj.weight"))
    
    def generate(self, prompt_ids, max_new_tokens=20):
        generated = prompt_ids.copy()
        for _ in range(max_new_tokens):
            input_ids = np.array([generated[-1]], dtype=np.int64)
            next_token = lib.llaisysQwen2ModelInfer(
                self.model_ptr,
                input_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                1
            )
            if next_token == self.meta.end_token:
                break
            generated.append(next_token)
        return generated
    
    def __del__(self):
        if hasattr(self, 'model_ptr') and self.model_ptr:
            lib.llaisysQwen2ModelDestroy(self.model_ptr) 
