import argparse
import tempfile
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import llaisys


def run_case(dtype, device_name):
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=63,
        pad_token_id=0,
    )
    if device_name == "cpu":
        torch_device = torch.device("cpu")
        llaisys_device = llaisys.DeviceType.CPU
    elif device_name == "iluvatar":
        torch_device = torch.device("cuda:0")
        llaisys_device = llaisys.DeviceType.ILUVATAR
    elif device_name == "metax":
        torch_device = torch.device("cuda:0")
        llaisys_device = llaisys.DeviceType.METAX
    else:
        raise ValueError(f"Unsupported device: {device_name}")
    reference = Qwen2ForCausalLM(config).to(device=torch_device, dtype=dtype).eval()
    inputs = torch.tensor([[1, 5, 9, 2]], dtype=torch.long, device=torch_device)

    with tempfile.TemporaryDirectory() as directory:
        model_path = Path(directory)
        reference.save_pretrained(model_path, safe_serialization=True)
        expected = reference.generate(
            inputs,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
        )[0].tolist()

        candidate = llaisys.models.Qwen2(model_path, llaisys_device)
        actual = candidate.generate(inputs[0].tolist(), max_new_tokens=4)

    assert actual == expected, (
        f"{dtype} token mismatch: {actual} != {expected}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "iluvatar", "metax"]
    )
    args = parser.parse_args()

    run_case(torch.float32, args.device)
    run_case(torch.bfloat16, args.device)
    print(
        f"\033[92mTiny Qwen2 inference tests passed on {args.device}!\033[0m"
    )


if __name__ == "__main__":
    main()
