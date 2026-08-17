# Assignment 4 Reproduction Report

## Supported platforms

| Platform | Hardware | Software stack | Runtime | Operators | Qwen2 inference |
| --- | --- | --- | --- | --- | --- |
| NVIDIA | GeForce RTX 5090 32 GB | CUDA Toolkit 12.8, SM 120 | Passed | Passed | Passed |
| MetaX | C500 64 GB | MACA 3.0.0.8 | Passed | Passed | Passed |

Both platforms support FP32, FP16, and BF16 operator execution. Linear,
RMSNorm, RoPE, SwiGLU, and Self-Attention use FP32 intermediate accumulation.

## Implementation summary

- Implemented device discovery, device selection, streams, host/device memory,
  synchronization, and H2H/H2D/D2H/D2D copies for both GPU runtimes.
- Implemented Add, Argmax, Embedding, Rearrange, Linear, RMSNorm, RoPE,
  SwiGLU, and Self-Attention GPU kernels.
- Self-Attention supports grouped-query attention, causal masking, and stable
  softmax.
- Adapted Qwen2 weight loading, Prefill, Decode, KV Cache, greedy Argmax, and
  token D2H transfer for GPU execution.

## Model

The end-to-end test uses:

```text
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
dtype: BF16
prompt: Who are you?
generation: greedy, up to 128 new tokens
```

## NVIDIA reproduction

```bash
export CUDA_PATH=/usr/local/cuda-12.8
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"

xmake f -c --nv-gpu=y -y
xmake
xmake install

export PYTHONPATH=python:test
python test/test_runtime.py --device nvidia
for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
    python "test/ops/${op}.py" --device nvidia
done
python test/test_infer.py \
    --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
    --device nvidia --test --max_steps 128
```

Observed on RTX 5090:

- Runtime test: passed.
- All operator tests, including large shapes and all three dtypes: passed.
- Rearrange device-copy test: passed.
- The full generated token sequence matched PyTorch exactly.
- One observed run took about 1.78 seconds in PyTorch and 2.04 seconds in
  LLAISYS. These values are functional-test timings, not a formal benchmark.

## MetaX reproduction

```bash
export MACA_PATH=/opt/maca
export PATH="$MACA_PATH/mxgpu_llvm/bin:$MACA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"

XMAKE_ROOT=y xmake f -c --metax-gpu=y -y
XMAKE_ROOT=y xmake
XMAKE_ROOT=y xmake install

export PYTHONPATH=python:test
python test/test_runtime.py --device metax
for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
    python "test/ops/${op}.py" --device metax
done
python test/test_infer.py \
    --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
    --device metax --test --max_steps 128
```

Observed on MetaX C500:

- Runtime test: passed.
- All operator tests, including large shapes and all three dtypes: passed.
- Rearrange device-copy test: passed.
- The full generated token sequence matched mcPyTorch exactly.
- One observed run took about 2.70 seconds in mcPyTorch and 5.69 seconds in
  LLAISYS. These values are functional-test timings, not a formal benchmark.

## Current limitations

- The implementation currently executes a model on one device.
- Kernels prioritize correctness and readability over peak performance.
- Argmax is serial and Linear uses a basic tiled kernel rather than vendor
  BLAS libraries.
- The attention kernel uses dynamic shared memory proportional to KV length;
  very long contexts require a tiled or streaming softmax implementation.
