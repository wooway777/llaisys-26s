import argparse

import llaisys


PROMPT_TOKENS = [151646, 151644, 15191, 525, 498, 30, 151645, 151648, 198]
EXPECTED_NEW_TOKENS = [91786, 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    model = llaisys.models.Qwen2(args.model, llaisys.DeviceType.NVIDIA)
    output = model.generate(PROMPT_TOKENS, max_new_tokens=2, top_k=1)
    expected = PROMPT_TOKENS + EXPECTED_NEW_TOKENS
    assert output == expected, f"expected {expected}, got {output}"
    print("NVIDIA_QWEN2_SMOKE: PASS")


if __name__ == "__main__":
    main()
