import argparse
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import llaisys
from llaisys.models import Qwen2
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, type=str)
    parser.add_argument("--prompt", default="Who are you?", type=str)
    parser.add_argument("--max_new_tokens", default=32, type=int)
    args = parser.parse_args()

    if args.model and os.path.isdir(args.model):
        model_path = args.model
    else:
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(
            args.model or "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    content = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    token_ids = tokenizer.encode(content)

    print(f"[llaisys] device=METAX model={model_path}")
    model = Qwen2(model_path, llaisys.DeviceType.METAX)
    start = time.time()
    outputs = model.generate(token_ids, max_new_tokens=args.max_new_tokens)
    elapsed = time.time() - start

    print("\n=== Result ===")
    print("Tokens:", outputs)
    print("Contents:", tokenizer.decode(outputs, skip_special_tokens=True))
    print(f"Time elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
