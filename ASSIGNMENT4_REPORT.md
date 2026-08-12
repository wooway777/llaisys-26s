# Assignment #4 Report

## 1. Overview

This submission adds support for two CUDA/CUDA-like GPU platforms:

- Iluvatar GPU
- MetaX C500

The implementation covers device runtime APIs, GPU operators, build-system
integration and Qwen2 inference.

## 2. Platform Status

| Platform | Runtime | Required operators | Qwen2 inference |
| --- | --- | --- | --- |
| CPU | Passed | Passed | Passed |
| Iluvatar | Passed | Passed | Passed |
| MetaX C500 | Passed | Passed | Passed |

The implemented operators are:

- add
- argmax
- embedding
- linear
- rms_norm
- rope
- self_attention
- swiglu

F32, F16 and BF16 are supported where required.

## 3. MetaX Test Environment

- GPU: MetaX C500
- MACA: 3.5.3.20
- mxcc: 1.0.0
- PyTorch: 2.8.0+metax3.5.3.9
- Full model: DeepSeek-R1-Distill-Qwen-1.5B

## 4. MetaX Reproduction

Build:

    source ~/.xmake/profile
    export XMAKE_ROOT=y
    xmake f -c --metax-gpu=y
    xmake -r llaisys
    xmake install -o . llaisys

Runtime test:

    PYTHONPATH=$PWD/python     python test/test_runtime.py --device metax

Operator tests:

    for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
        PYTHONPATH=$PWD/python         python test/ops/${op}.py --device metax || exit 1
    done

Tiny Qwen2:

    PYTHONPATH=$PWD/python     python test/test_qwen2_tiny.py --device metax

Full model inference:

    PYTHONPATH=$PWD/python     python test/test_infer.py         --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B         --device metax         --test

Observed result:

    Tiny Qwen2 inference tests passed on metax!

    DeepSeek-R1-Distill-Qwen-1.5B
    Time elapsed: 33.67s
    Test passed!

## 5. Iluvatar Reproduction

Build:

    xmake f -c --iluvatar-gpu=y
    xmake -r llaisys
    xmake install -o . llaisys

Runtime:

    python test/test_runtime.py --device iluvatar

Operators:

    for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
        python test/ops/${op}.py --device iluvatar || exit 1
    done

The Iluvatar runtime, required operators and Qwen2 inference path were
verified during development.

## 6. Implementation Notes

MetaX runtime operations are implemented with MACA runtime APIs. MetaX GPU
kernels are compiled with mxcc.

For MetaX F32 linear and self-attention GEMM operations, mcBLAS is used with
TF32 tensor-op math mode to match the numerical behavior of the MetaX PyTorch
reference implementation.

The Iluvatar and MetaX implementations are isolated behind their respective
build options. The default CPU build does not require either GPU SDK.

## 7. Regression

A clean default CPU build and CPU runtime, tensor and operator regression tests
were executed successfully after integrating both GPU backends.

A clean MetaX build, runtime tests, all required operator tests, Tiny Qwen2
inference and full DeepSeek-R1-Distill-Qwen-1.5B inference were also executed
successfully on the final submission tree.
