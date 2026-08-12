# LLAISYS 作业报告

> 提交 PR 到 [wooway777/llaisys-26s](https://github.com/wooway777/llaisys-26s)
> 覆盖作业：作业1（Tensor）、作业2（CPU 算子）、作业3（LLM 推理）、作业4（CUDA × 2 平台：NVIDIA + 芯动 Iluvatar）

---

## 1. 概述

本仓库实现了 LLAISYS 从零搭建 AI 系统的四个作业：

- **作业1**：实现 `src/tensor/tensor.hpp` 中声明的 `load / isContiguous / view / permute / slice`，通过 `test/test_tensor.py`。
- **作业2**：实现 8 个 CPU 算子（argmax / embedding / linear / rms_norm / rope / self_attention / swiglu / add），支持 F32 / F16 / BF16 三种数据类型，通过 `test/ops/*.py`。
- **作业3**：用 C/C++ 在 LLAISYS 后端实现 DeepSeek-R1-Distill-Qwen-1.5B 推理（含增量 KV Cache），Python 侧仅做 ctypes 包装与权重加载，不依赖 PyTorch 等框架做推理逻辑，输出与 transformers 逐 token 一致。
- **作业4**：将整个系统扩展到 GPU。实现 CUDA Runtime API、8 个算子及模型推理的 GPU 版本，在 **NVIDIA（CUDA）** 和 **芯动 Iluvatar（天垓 CoreX）** 两个平台上全部通过验收测试。

## 2. 运行环境

### 2.1 本机（NVIDIA 平台）

| 项目 | 值 |
|---|---|
| 操作系统 | Arch Linux（kernel 7.1.4-arch1-1） |
| CPU | x86_64 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB，驱动 610.43.03） |
| 编译器 | gcc 16.1.1，nvcc 13.3（CUDA 13.3，`/home/zyc/cuda-env`） |
| 构建工具 | xmake 3.x |
| Python | 3.13（miniforge，配合 transformers / torch） |

### 2.2 天垓节点（芯动 Iluvatar 平台）

| 项目 | 值 |
|---|---|
| 硬件 | 天垓 Iluvatar BI-V150（CoreX，CUDA 兼容架构） |
| SDK | `/usr/local/corex`（编译器 `clang++`，`-x ivcore --offload-arch=native`） |
| 构建工具 | xmake 3.x（`XMAKE_ROOT=y`） |
| 系统 | Linux（root） |

> 说明：本机无法编译 CoreX 代码（无 SDK），国产卡部分在天垓真机节点上编译并验证。

## 3. 构建说明

```bash
# 常规 CPU 构建
xmake && xmake install && pip install ./python/

# 开启 NVIDIA GPU 支持（作业4）
xmake f --nv-gpu=y -cv
xmake && xmake install && pip install ./python/

# 开启 Iluvatar CoreX 支持（作业4，需在天垓节点、CoreX SDK 环境下）
xmake f --corex-gpu=y -cv
xmake && xmake install
```

平台开关通过宏 `ENABLE_NVIDIA_API` / `ENABLE_COREX_API` 控制：不开开关时 CUDA/CoreX 代码完全不编译，保证无 GPU 环境也能正常构建（作业1/2/3 不受影响）。

## 4. 分作业复现步骤与结果

### 4.1 作业1 — Tensor

```bash
python test/test_tensor.py
```

```
===Test load===
===Test view===
===Test permute===
===Test slice===
Test passed!
```

**结果：通过** ✅

### 4.2 作业2 — CPU 算子

```bash
python test/ops/argmax.py --device cpu
python test/ops/embedding.py --device cpu
python test/ops/linear.py --device cpu
python test/ops/rms_norm.py --device cpu
python test/ops/rope.py --device cpu
python test/ops/self_attention.py --device cpu
python test/ops/swiglu.py --device cpu
python test/ops/add.py --device cpu
```

8 个算子逐一输出 `Test passed!`，**全部通过** ✅（均与 PyTorch 参考实现对比，覆盖 F32/F16/BF16）。

### 4.3 作业3 — LLM 推理（CPU）

```bash
python test/test_infer.py --test --model [模型路径] --max_steps 16
```

模型：DeepSeek-R1-Distill-Qwen-1.5B。`--test` 模式固定贪心解码（top_k=1, top_p=1.0, temperature=1.0），与 transformers 输出逐 token 对比。

```
Tokens:
[151646, 151644, 15191, 525, 498, 30, 151645, 151648, 198, 91786, 0, 358, 2776, 18183, 39350, 10911, 16, 11, 458, 20443, 11229, 17847, 3465, 553, 18183]
Contents:
<User>Who are you?<Assistant><think>Greetings! I'm DeepSeek-R1, an artificial intelligence assistant created by Deep...
Test passed!
```

**结果：通过** ✅（生成 token 与 HF 完全一致，含增量 KV Cache 加速）

### 4.4 作业4 — NVIDIA（CUDA）

```bash
# 构建
xmake f --nv-gpu=y -cv
xmake && xmake install && pip install ./python/

# 运行时测试
python test/test_runtime.py --device nvidia
#   Found 1 nvidia devices
#   Testing device 0... Passed
#   Test passed!

# 算子测试（8 个，逐一 Test passed!）
python test/ops/add.py --device nvidia
python test/ops/argmax.py --device nvidia
python test/ops/embedding.py --device nvidia
python test/ops/linear.py --device nvidia
python test/ops/rms_norm.py --device nvidia
python test/ops/rope.py --device nvidia
python test/ops/self_attention.py --device nvidia
python test/ops/swiglu.py --device nvidia

# 模型推理
python test/test_infer.py --test --model [模型路径] --max_steps 16 --device nvidia
#   Tokens 与 CPU/HF 完全一致（同上文序列）
#   Time elapsed: 1.29s
#   Test passed!
```

**结果：runtime / 8 算子 / 推理 全部通过** ✅，推理 token 与 CPU、HF 三方一致。

### 4.5 作业4 — 芯动 Iluvatar（天垓 CoreX）

在具备 CoreX SDK 的天垓节点上执行：

```bash
export PATH=$PATH:/root/.local/bin && export XMAKE_ROOT=y
xmake f --corex-gpu=y -cv
xmake && xmake install

# 运行时测试
python test/test_runtime.py --device corex
#   Test passed!

# 算子测试（8 个，逐一 Test passed!）
python test/ops/add.py --device corex
python test/ops/argmax.py --device corex
python test/ops/embedding.py --device corex
python test/ops/linear.py --device corex
python test/ops/rms_norm.py --device corex
python test/ops/rope.py --device corex
python test/ops/self_attention.py --device corex
python test/ops/swiglu.py --device corex

# 模型推理
python test/test_infer.py --test --model [模型路径] --max_steps 8 --device corex
#   Token 与 HF 完全一致
#   Test passed!
```

**结果：runtime / 8 算子 / 推理 全部通过** ✅（2026-08-12 于天垓真机验证）

## 5. 平台支持状态

| 平台 | 设备 | 构建 | runtime | 8 算子 | 模型推理 | 状态 |
|---|---|---|---|---|---|---|
| CPU | x86_64 主机 | ✅ | ✅ | ✅ 8/8 | ✅ token 一致 | **全部通过** |
| NVIDIA | RTX 4060 Laptop | ✅ | ✅ | ✅ 8/8 | ✅ token 一致 | **全部通过** |
| 芯动 Iluvatar | 天垓 BI-V150 (CoreX) | ✅ | ✅ | ✅ 8/8 | ✅ token 一致 | **全部通过** |

三个平台推理输出 token 序列完全一致，且与 transformers（HF）贪心解码结果逐 token 相同。

## 6. 实现要点

- **分层目录结构**：每个算子 `src/ops/<op>/` 下按 `cpu/`、`nvidia/`、`corex/` 组织实现，`op.cpp` 按 `--device` 分发；`xmake/nvidia.lua`、`xmake/corex.lua` 配置对应工具链。
- **类型支持**：所有算子统一支持 F32 / F16 / BF16，CPU 与 GPU 数值路径一致（`toFloat`/`fromFloat`）。
- **CUDA Runtime**：`src/device/nvidia/nvidia_runtime_api.cu` 实现内存分配/拷贝/流/同步等 Runtime API；CoreX 侧按同一接口实现。
- **模型推理**：`src/llaisys/qwen2.cc` 用 C++ 实现 Qwen2 前向（Embedding → 各层 Attention/MLP → LM Head），增量 KV Cache，仅生成新 token 的 attention；Python 侧 `models/qwen2.py` 只做 safetensors 权重加载与 ctypes 调用。
- **数值一致**：GPU 结果 ≈ CPU 结果 ≈ HF 结果，是 `test_infer.py --device <平台>` 逐 token 能对齐的前提。

## 7. 关键问题排查记录

- **CoreX 的 rms_norm / rope 签名错位 bug**：CoreX 入口函数参数顺序与框架 `op.cpp` 的调用不一致（`eps/rows/hidden` 顺序颠倒），导致核函数实际收到 `width=0`（rms_norm 输出全零）、`theta=0`（rope 角度恒 0、输出等于输入）。通过 debug 打印定位后统一为与 NVIDIA 路径一致的 `(type, rows, hidden_size, eps)` / `(type, seq_len, num_heads, head_dim, theta)` 签名，问题解决。
- **GPU 测试环境**：测试需以 `PYTHONPATH` 指向源码 `python/` 并设置 `LD_LIBRARY_PATH` 指向 CUDA 库，避免加载旧的 site-packages 安装。
- **构建仅用 release**：CoreX debug 构建曾疑似导致 GPU 挂起，全程使用 release 构建。

## 8. 提交内容

- 作业1：`src/tensor/tensor.cpp`
- 作业2：`src/ops/<op>/cpu/*` + `src/ops/<op>/op.cpp`
- 作业3：`src/llaisys/qwen2.cc`、`python/llaisys/models/qwen2.py`、`python/llaisys/libllaisys/llaisys_qwen2.py`
- 作业4：`src/device/{nvidia,corex}/*`、`src/ops/<op>/{nvidia,corex}/*`、`xmake/{nvidia,corex}.lua`、`xmake.lua`
