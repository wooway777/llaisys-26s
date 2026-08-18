import gc  # Python's garbage collector; used to free the HF model's memory before loading the llaisys model
from test_utils import *  # Test helpers: torch_device(), llaisys_device(), llaisys_dtype(), etc.

import argparse  # Standard library for parsing command-line arguments (--device, --prompt, ...)
from transformers import AutoModelForCausalLM, AutoTokenizer  # Hugging Face: load a pretrained LLM + its tokenizer
import torch  # PyTorch: provides bfloat16 dtype, no_grad(), and .to(device) for the HF reference model
from huggingface_hub import snapshot_download  # Downloads a model repo from the HF Hub into the local cache
import os  # Standard library: os.path.isdir() to check whether a local model directory exists
import time 
import llaisys  # The framework under test
import sys  # Standard library: used below to re-wrap stdout
import io  # Standard library: io.TextIOWrapper used to re-wrap sys.stdout

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")  # Re-wrap stdout with UTF-8 so Chinese output isn't garbled


def load_hf_model(model_path=None, device_name="cpu"):
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

    if model_path and os.path.isdir(model_path):
        print(f"Loading model from local path: {model_path}")
    else:
        print(f"Loading model from Hugging Face: {model_id}")
        # snapshot_download(): downloads all files of the repo (weights, config, tokenizer) into the
        # local HF cache and returns the absolute path to the downloaded directory.
        model_path = snapshot_download(model_id)
    # AutoTokenizer.from_pretrained(): loads the tokenizer from the local model dir (or HF Hub).
    # trust_remote_code=True allows running the custom tokenizer code shipped with R1-Distill-Qwen.
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # AutoModelForCausalLM.from_pretrained(): loads the causal language model.
    # torch_dtype=torch.bfloat16 loads weights in bf16 to save memory;
    # device_map=torch_device(device_name) places the model on CPU or CUDA (test_utils helper);
    # trust_remote_code=True enables the model's custom architecture code.
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=torch_device(device_name),
        trust_remote_code=True,
    )

    return tokenizer, model, model_path


def hf_infer(
    prompt, tokenizer, model, max_new_tokens=128, top_p=0.8, top_k=50, temperature=0.8
):
    # apply_chat_template(): formats the raw conversation into the model's chat template, producing
    # the full prompt string (e.g. "<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n").
    # add_generation_prompt=True appends the assistant-start marker so the model continues from there;
    # tokenize=False returns the string rather than token ids.
    input_content = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    # encode(): converts text to a tensor of token ids; return_tensors="pt" returns a torch Tensor;
    # .to(model.device) moves it to the same device the HF model was loaded on.
    inputs = tokenizer.encode(input_content, return_tensors="pt").to(model.device)
    # no_grad(): disables autograd/gradient tracking since we only run inference (saves memory/time).
    with torch.no_grad():
        # model.generate(): autoregressively generates new tokens. max_new_tokens caps the number of
        # newly generated tokens; top_k/top_p/temperature configure the sampling strategy.
        # Returns a tensor of shape (1, prompt_len + generated).
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
        )
    # decode(): maps token ids back to text; skip_special_tokens=True strips control tokens
    # (e.g. <|endoftext|>, <|im_end|>). outputs[0] is the first (only) sequence in the batch.
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return outputs[0].tolist(), result  # .tolist() converts the token tensor to a plain Python list


def load_llaisys_model(model_path, device_name):
    # llaisys.models.Qwen2(model_path, device): constructs the llaisys Qwen2 model directly from the
    # local model directory (reads config.json + all *.safetensors weights) on the given device.
    # llaisys_device() is a test_utils helper mapping "cpu"->DeviceType.CPU / "nvidia"->DeviceType.NVIDIA.
    model = llaisys.models.Qwen2(model_path, llaisys_device(device_name))
    return model


def llaisys_infer(
    prompt, tokenizer, model, max_new_tokens=128, top_p=0.8, top_k=50, temperature=0.8
):
    # Same chat-template step as hf_infer: builds the full model prompt string.
    input_content = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    # encode(): here returns a plain Python list of ints (no return_tensors), which is what
    # llaisys's Qwen2.generate() expects as its `inputs` argument.
    inputs = tokenizer.encode(input_content)
    # llaisys model.generate(): greedy (argmax) autoregressive generation until the eos token or max_new_tokens; 
    # Returns the full sequence (prompt + generated) as a Python list of token ids.
    outputs = model.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
    )

    return outputs, tokenizer.decode(outputs, skip_special_tokens=True)


if __name__ == "__main__":
    # argparse: declares the CLI flags, then parse_args() reads them from the command line.
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia"], type=str)
    parser.add_argument("--model", default=None, type=str)  # local model path; None => download from HF
    parser.add_argument("--prompt", default="Who are you?", type=str)
    parser.add_argument("--max_steps", default=128, type=int)
    parser.add_argument("--top_p", default=0.8, type=float)
    parser.add_argument("--top_k", default=50, type=int)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--test", action="store_true")  # --test runs a deterministic comparison vs HF

    args = parser.parse_args()

    top_p, top_k, temperature = args.top_p, args.top_k, args.temperature
    if args.test:
        # In test mode use fully greedy sampling on both sides so outputs are deterministic and comparable.
        top_p, top_k, temperature = 1.0, 1, 1.0

    tokenizer, model, model_path = load_hf_model(args.model, args.device)

    # Example prompt
    start_time = time.time()  # Record the reference (HF) inference time
    tokens, output = hf_infer(
        args.prompt,
        tokenizer,
        model,
        max_new_tokens=args.max_steps,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
    )
    end_time = time.time()

    del model  # Release the HF model (and its weights)
    gc.collect()  # Force garbage collection so the freed memory is usable by the llaisys model

    print("\n=== Answer ===\n")
    print("Tokens:")
    print(tokens)
    print("\nContents:")
    print(output)
    print("\n")
    print(f"Time elapsed: {(end_time - start_time):.2f}s\n")

    model = load_llaisys_model(model_path, args.device)
    start_time = time.time()  # Record the llaisys inference time
    llaisys_tokens, llaisys_output = llaisys_infer(
        args.prompt,
        tokenizer,
        model,
        max_new_tokens=args.max_steps,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
    )

    end_time = time.time()

    print("\n=== Your Result ===\n")
    print("Tokens:")
    print(llaisys_tokens)
    print("\nContents:")
    print(llaisys_output)
    print("\n")
    print(f"Time elapsed: {(end_time - start_time):.2f}s\n")

    if args.test:
        assert llaisys_tokens == tokens  # llaisys's token sequence must match the HF reference exactly
        print("\033[92mTest passed!\033[0m\n")
