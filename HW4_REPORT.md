# 作业四简要报告

## 任务目标

本次作业目标是在原有 CPU 实现之外，为 LLAISYS 增加两个 GPU 平台后端，并完成基础 runtime、算子和推理链路验证。

本次实现支持的平台为：

| 平台 | 设备类型 | 当前状态 |
| --- | --- | --- |
| CPU | `LLAISYS_DEVICE_CPU` | 原有后端，保留支持 |
| NVIDIA CUDA | `LLAISYS_DEVICE_NVIDIA` | 已完成，runtime / ops / inference 测试通过 |
| 沐曦 MetaX MACA | `LLAISYS_DEVICE_MACA` | 已完成，runtime / ops / inference 测试通过 |

## 主要修改内容

1. 增加设备类型
   - 在 `include/llaisys.h` 中新增 `LLAISYS_DEVICE_NVIDIA` 和 `LLAISYS_DEVICE_MACA`。
   - 在 Python 侧 `llaisys_types.py` 中同步新增设备枚举。

2. 增加 Runtime 后端
   - NVIDIA 后端封装 CUDA runtime API。
   - MACA 后端封装 MACA runtime API，例如 `mcMalloc`、`mcFree`、`mcMemcpy`、`mcStreamCreate` 等。
   - 在 `src/device/runtime_api.cpp` 中按照设备类型分发到对应 runtime。

3. 增加 GPU 算子后端
   - 为以下算子补充 NVIDIA / MACA 后端实现：
     - `add`
     - `argmax`
     - `embedding`
     - `linear`
     - `rms_norm`
     - `rope`
     - `self_attention`
     - `swiglu`
   - 每个 `op.cpp` 根据 tensor 的 `deviceType()` 分发到 CPU、NVIDIA 或 MACA 实现。

4. 修改构建系统
   - 新增 `xmake/nvidia.lua` 和 `xmake/maca.lua`。
   - 在 `xmake.lua` 中新增构建选项：

```bash
--nv-gpu=y
--maca-gpu=y
```

5. 修改测试入口
   - 测试脚本支持 `--device nvidia` 和 `--device maca`。
   - MACA 平台在 Python 侧映射到 PyTorch 的 `cuda` 设备接口，用于和 torch reference 结果对齐。

## 复现流程

### NVIDIA CUDA 平台

测试环境：本地 NVIDIA GPU 容器。

构建命令：

```bash
cd /workspace/InfiniTensorProject/llaisys/llaisys-26s
/root/.local/bin/xmake f --nv-gpu=y --maca-gpu=n --root
/root/.local/bin/xmake -y --root
/root/.local/bin/xmake install --root
```

测试命令：

```bash
PYTHONPATH=python python3 -u test/test_runtime.py --device nvidia
PYTHONPATH=python python3 -u test/test_ops.py --device nvidia
PYTHONPATH=python python3 -u test/test_infer.py \
  --device nvidia \
  --model models/DeepSeek-R1-Distill-Qwen-1.5B \
  --max_steps 1 \
  --test
```

测试结果：

| 测试项 | 结果 |
| --- | --- |
| `test_runtime.py --device nvidia` | Passed |
| `test_ops.py --device nvidia` | Passed |
| `test_infer.py --device nvidia --test` | Passed |

说明：本地 NVIDIA 环境完整推理较慢，因此回归记录中使用 `--max_steps 1 --test` 做最小推理链路对齐验证，输出 token 与 Hugging Face reference 一致。

### 沐曦 MetaX MACA 平台

测试环境：远端沐曦 MetaX C500 机器。

设备信息：

```text
GPU: MetaX C500
MACA Version: 3.0.0.8
SDK Path: /opt/maca
Compiler: /opt/maca/mxgpu_llvm/bin/mxcc
```

环境变量：

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/mxdriver/lib:/opt/maca/ompi/lib:$LD_LIBRARY_PATH
```

构建命令：

```bash
cd /root/llaisys-26s
PATH=/root/maca-toolchain:$PATH /root/.local/bin/xmake f -c --maca-gpu=y --nv-gpu=n --root
PATH=/root/maca-toolchain:$PATH /root/.local/bin/xmake -r -y --root
PATH=/root/maca-toolchain:$PATH /root/.local/bin/xmake install --root
```

说明：MACA 平台使用 `mxcc` 编译。由于 xmake 对 `mxcc` 的自动识别不完整，远端测试时使用了一个轻量 wrapper，将 `g++/gcc` 转发到 `mxcc`，并过滤掉少量 `mxcc` 不支持的编译参数。

测试命令：

```bash
cd /root/llaisys-26s

MACA_PATH=/opt/maca \
LD_LIBRARY_PATH=/opt/maca/lib:/opt/mxdriver/lib:/opt/maca/ompi/lib:$LD_LIBRARY_PATH \
PYTHONPATH=python \
/opt/conda/bin/python -u test/test_runtime.py --device maca

MACA_PATH=/opt/maca \
LD_LIBRARY_PATH=/opt/maca/lib:/opt/mxdriver/lib:/opt/maca/ompi/lib:$LD_LIBRARY_PATH \
PYTHONPATH=python \
/opt/conda/bin/python -u test/test_ops.py --device maca

MACA_PATH=/opt/maca \
LD_LIBRARY_PATH=/opt/maca/lib:/opt/mxdriver/lib:/opt/maca/ompi/lib:$LD_LIBRARY_PATH \
PYTHONPATH=python \
/opt/conda/bin/python -u test/test_infer.py \
  --device maca \
  --model models/DeepSeek-R1-Distill-Qwen-1.5B \
  --test
```

测试结果：

| 测试项 | 结果 |
| --- | --- |
| `test_runtime.py --device maca` | Passed |
| `test_ops.py --device maca` | Passed |
| `test_infer.py --device maca --test` | Passed |

推理测试中，LLAISYS MACA 输出 token 与 Hugging Face reference 对齐，测试最终输出 `Test passed!`。

## 平台支持状态总结

| 平台 | Runtime | Ops | Inference | 状态 |
| --- | --- | --- | --- | --- |
| CPU | 支持 | 支持 | 支持 | 原有支持 |
| NVIDIA CUDA | 支持 | 支持 | 支持 | 已验证通过 |
| 沐曦 MACA | 支持 | 支持 | 支持 | 已验证通过 |

## 当前限制

1. GPU 算子目前以 correctness 为主，kernel 实现较朴素，尚未针对性能做深入优化。
2. MACA 构建依赖远端机器的 `/opt/maca` 和 `/opt/mxdriver` 环境。
3. MACA 平台当前测试通过 MetaX C500 环境验证，其他 MACA 设备尚未单独验证。

## CI 状态

本地和远端手动测试已通过。提交 Pull Request 后仍需要等待 GitHub CI 自动运行并确认通过。
