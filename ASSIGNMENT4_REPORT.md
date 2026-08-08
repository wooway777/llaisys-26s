# 作业 #4 报告 — CUDA 集成进 LLAISYS

## 支持平台与状态

| 平台 | 状态 | 说明 |
|---|---|---|
| **NVIDIA（CUDA）** | ✅ 完成 | RTX 4090（CUDA 12.8），原生 `nvcc` 编译，`xmake/nvidia.lua`，`--nv-gpu=y`。Runtime API、8 个算子、Qwen2 设备侧推理全部验证通过。 |
| **MetaX（MACA）** | ✅ 完成 | MetaX C500（MACA 3.3.0，驱动 3.8.30），经 CUDA 兼容编译器 `cucc`（cu-bridge）编译，`xmake/maca.lua`，`--mx-gpu=y`。复用同一套 CUDA 源码。 |

两个平台共用同一份 CUDA 源码树（`src/device/nvidia/`、`src/ops/<op>/nvidia/`），框架层设备类型均为 `DeviceType.NVIDIA`（CUDA Runtime 语义）。

## MetaX 接入方式

作业 #4 要求从 Nvidia、Iluvatar、Metax、Moore Threads 中选择**两款**平台。沐曦（MetaX）MACA 工具链自带一套名为 **cu-bridge** 的 CUDA 兼容层（`<MACA>/tools/cu-bridge`）：

- `bin/cucc` — 兼容 `nvcc` 的编译器驱动，把 CUDA 源码交给 MACA 编译器 `mxcc`，自动加上 cu-bridge 的 CUDA 头文件，并链接 MACA 的 CUDA 兼容运行时（`libruntime_cu`）。
- `include/cuda_runtime.h`、`cuda_bf16.h` 等 — CUDA 头文件（`cudaMemcpy`、`cudaGetDeviceCount`、`__half`、`__nv_bfloat16` 等）。

因此，在 NVIDIA 上运行的**同一份** CUDA Runtime API 与算子内核源码，经此兼容层即可在 MetaX 硬件上编译运行。本方案的接入只增加构建配置，不改任何内核或框架代码：

- `xmake/maca.lua` 镜像 `xmake/nvidia.lua`，带两处 MetaX 特有修复：
  1. `set_policy("build.cuda.devlink", false)` — cucc 产物自包含（`cuda.rdc=false`），且 MACA 工具链没有 nvcc 的 `-dlink` 设备链接阶段。
  2. `target:set("syslinks", …)` — nvcc 专属的静态库 `cudadevrt`/`cudart_static` 不随 MACA 发布；host 代码改链 MACA 的 CUDA 兼容运行时 `libruntime_cu`。
- `xmake.lua`：新增 `--mx-gpu` 选项（与 `--nv-gpu` 互斥），把 `llaisys-device-maca` / `llaisys-ops-maca` 静态库接入构建，并定义相同的 `ENABLE_NVIDIA_API` 宏。

## 复现步骤

### 构建机前置条件

- MetaX MACA 工具链位于 `MACA_PATH`（默认 `/opt/maca`）：`mxcc`、`libruntime_cu`。
- cu-bridge SDK 目录：把 `<MACA>/tools/cu-bridge` 复制到可写位置，并把 `bin/cucc` 改名为 `bin/nvcc`（这样 xmake 的 CUDA SDK 探测才能识别）。`cucc` 通过自身绝对路径定位 `conf.json` / `gomxccbin`，所以复制必须保留 cu-bridge 完整目录结构，且用真实路径调用（软链会失败）。
- `xmake`、`python3`、`torch`（MetaX 版，`torch.cuda.is_available()` 为 True）、`transformers`、`accelerate`。

### 构建与安装（MetaX）

```bash
export XMAKE_ROOT=y                    # xmake 以 root 运行需要该变量
export MACA_PATH=/opt/maca
export CUDA_PATH=/opt/mx-cuda-sdk      # cu-bridge SDK 复制目录（内含 bin/nvcc）
xmake f -c
xmake f -y --mx-gpu=y --cuda=/opt/mx-cuda-sdk
xmake
xmake install
pip install ./python/ --force-reinstall --no-deps
```

### 运行测试

```bash
# Runtime API
python test/test_runtime.py --device nvidia

# 8 个算子（add/argmax/embedding/linear/rms_norm/rope/self_attention/swiglu）
python test/ops/<op>.py --device nvidia

# 模型推理（与 PyTorch 逐 token 对比）
python test/test_infer.py --model <model_dir> --test --device nvidia --max_steps 4
python test/test_infer.py --model <model_dir> --test --device nvidia --max_steps 128

# CPU 回归（同一共享库，设备感知拷贝退化为 memcpy）
python test/test_tensor.py && python test/test_runtime.py --device cpu
python test/ops/<op>.py --device cpu
```

## 结果

| 测试 | MetaX C500 结果 |
|---|---|
| `test_runtime.py --device nvidia` | ✅ 发现 1 个设备，memcpy H2D/D2D/D2H 校验一致 |
| 8 个算子 `--device nvidia`（f32/f16/bf16 × 基础与大尺寸） | ✅ 全部通过 |
| `test_infer.py --test --max_steps 4` | ✅ 与 PyTorch 逐 token 完全一致 |
| `test_infer.py --test --max_steps 128` | ✅ 与 PyTorch 逐 token 完全一致，128 个新 token 用时 **31.36s** |
| CPU 回归（tensor/runtime/utils/8 算子） | ✅ 全部通过 |

说明：

- MetaX 验证机器：MetaX C500（64 GB HBM），MACA 3.3.0.15，内核驱动 3.8.30，`torch 2.8.0+metax3.3.0.2`。
- 模型：`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`（ModelScope 快照，BF16 权重）。
- 算子为语义对齐实现（未用 cuBLAS/cuDNN），与 NVIDIA 平台一致，刻意不用加速库，保证与 PyTorch 逐 token 对比是 bit 级一致。
