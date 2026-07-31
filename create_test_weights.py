import numpy as np
import safetensors.torch
import torch
import os

def create_test_model(path, config):
    L = config["num_hidden_layers"]
    H = config["hidden_size"]
    I = config["intermediate_size"]
    V = config["vocab_size"]
    N = config["num_attention_heads"]
    K = config["num_key_value_heads"]
    D = H // N

    tensors = {}
    # 使用 float16 的随机小值
    tensors["model.embed_tokens.weight"] = torch.randn(V, H).half() * 0.02
    tensors["model.norm.weight"] = torch.ones(H).half()  # 简单起见用全1
    tensors["lm_head.weight"] = torch.randn(V, H).half() * 0.02

    for i in range(L):
        prefix = f"model.layers.{i}."
        tensors[f"{prefix}input_layernorm.weight"] = torch.ones(H).half()
        tensors[f"{prefix}self_attn.q_proj.weight"] = torch.randn(H, H).half() * 0.02
        tensors[f"{prefix}self_attn.q_proj.bias"] = torch.zeros(H).half()
        tensors[f"{prefix}self_attn.k_proj.weight"] = torch.randn(K*D, H).half() * 0.02
        tensors[f"{prefix}self_attn.k_proj.bias"] = torch.zeros(K*D).half()
        tensors[f"{prefix}self_attn.v_proj.weight"] = torch.randn(K*D, H).half() * 0.02
        tensors[f"{prefix}self_attn.v_proj.bias"] = torch.zeros(K*D).half()
        tensors[f"{prefix}self_attn.o_proj.weight"] = torch.randn(H, H).half() * 0.02
        tensors[f"{prefix}post_attention_layernorm.weight"] = torch.ones(H).half()
        tensors[f"{prefix}mlp.gate_proj.weight"] = torch.randn(I, H).half() * 0.02
        tensors[f"{prefix}mlp.up_proj.weight"] = torch.randn(I, H).half() * 0.02
        tensors[f"{prefix}mlp.down_proj.weight"] = torch.randn(H, I).half() * 0.02

    os.makedirs(path, exist_ok=True)
    safetensors.torch.save_file(tensors, os.path.join(path, "model.safetensors"))

if __name__ == "__main__":
    config = {
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 256,
        "vocab_size": 1000,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    create_test_model("test_model", config)
    print("Test model created in ./test_model")