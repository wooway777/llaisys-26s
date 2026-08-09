# 作业 #1-#4 提交报告

作业 #1-#4 已全部完成：张量部分（load / isContiguous / view / permute / slice）、7 个 CPU 算子（argmax / embedding / linear / rms_norm / rope / self_attention / swiglu）、Qwen2 模型推理（含 KV-Cache）都已实现；CUDA 部分实现了 Runtime API 和全部算子的 CUDA 版本，在 NVIDIA 与天数两块平台上均通过测试，生成结果与 PyTorch 逐 token 一致。

## 1. 复现流程

### 1.1 本地 CPU（Windows）

依赖：xmake、MSVC、Python >= 3.9、PyTorch / Transformers、ml_dtypes（读取 bf16 权重必需）。

```powershell
xmake f -c
xmake
xmake install
cd test
set PYTHONPATH=..\python
python test_tensor.py
python test_runtime.py --device cpu
python ops\add.py --device cpu
python ops\argmax.py --device cpu
python ops\embedding.py --device cpu
python ops\linear.py --device cpu
python ops\rms_norm.py --device cpu
python ops\rope.py --device cpu
python ops\self_attention.py --device cpu
python ops\swiglu.py --device cpu
python test_infer.py --model ..\models\DeepSeek-1.5B --test --device cpu
```

测试需要把 PYTHONPATH 指向本仓库的 python/ 目录，否则 import llaisys 会加载 site-packages 里的旧版本包，测试结果不对。

### 1.2 NVIDIA

在 RTX 5090（CUDA 12.8）上验证：

```bash
cd /root/llaisys-26s
export XMAKE_ROOT=y
source ~/.xmake/profile
xmake f --nv-gpu=y -cv
xmake
xmake install
cd test
PYTHONPATH=../python python3 test_runtime.py --device nvidia
PYTHONPATH=../python python3 test_infer.py --model ../models/DeepSeek-1.5B --test --device nvidia
```

算子测试和 1.1 一样，test/ops/ 下的脚本逐个加 --device nvidia 运行。

### 1.3 天数

天数的 nvcc 是占位脚本（工具链为 corex-4.4.0，类 CUDA），xmake 无法直接使用，因此采用手动编译脚本 build_corex.sh：CPU 部分由 g++ 编译，.cu 部分由 corex clang++ 编译。

```bash
cd /root/llaisys-26s
bash build_corex.sh
cd test
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib:/usr/local/corex/lib:/usr/local/cuda-10.2/lib64
PYTHONPATH=../python python3 test_runtime.py --device nvidia
PYTHONPATH=../python python3 test_infer.py --model ../models/DeepSeek-1.5B --test --device nvidia
```

## 2. 复现结果

### 2.1 测试用例

| 测试 | 本地 CPU | NVIDIA RTX 5090 | 天数 MR-V100 |
|---|---|---|---|
| test_tensor | 通过 | 通过 | 通过 |
| test_runtime | 通过 | 通过 | 通过 |
| add / argmax / embedding / linear / rms_norm / rope / self_attention / swiglu | 8/8 通过 | 8/8 通过 | 8/8 通过 |
| test_infer --test（128 token，与 PyTorch 逐 token 一致） | 通过 | 通过 | 通过 |

本地 CPU 测试输出：

![本地 CPU 测试输出](figures/cpu_test.png)

天数平台测试输出：

![天数 runtime 测试输出](figures/tianshu_runtime.png)

![天数 test_infer 测试输出](figures/tianshu_infer.png)

上图为 --max_steps 16 的演示输出；完整 128 token 结果见下表（LLAISYS 24.55s）。

NVIDIA 平台测试输出：

![NVIDIA RTX 5090 测试输出](figures/nvidia_test.png)

### 2.2 端到端推理耗时

模型：DeepSeek-R1-Distill-Qwen-1.5B，--test 模式生成 128 token，LLAISYS 推理耗时：

| 平台 | LLAISYS 推理耗时 | 备注 |
|---|---|---|
| 本地 CPU | ~260 s | HF 参考在 CPU 上约 18 s |
| NVIDIA RTX 5090 | 4.29 s | HF 参考固定跑 CPU，约 92 s |
| 天数 MR-V100 | 24.55 s | HF 参考固定跑 CPU，约 1283 s |

三个平台的生成 token 序列与 HuggingFace Transformers 完全一致。

## 3. 平台支持情况

| 平台 | 设备类型 | 编译方式 | Runtime API | CUDA 算子 | 模型推理 | 状态 |
|---|---|---|---|---|---|---|
| CPU | LLAISYS_DEVICE_CPU | xmake（gcc / clang / MSVC） | CPU 实现 | 不适用 | 支持 | 完成 |
| NVIDIA | LLAISYS_DEVICE_NVIDIA | xmake + nvcc（--nv-gpu=y） | CUDA Runtime | 8/8 | 支持 | 完成 |
| 天数 | LLAISYS_DEVICE_NVIDIA | build_corex.sh（corex clang++） | CUDA Runtime（兼容） | 8/8 | 支持 | 完成 |

## 4. 实现说明

- CUDA Runtime API 位于 src/device/nvidia/nvidia_runtime_api.cu，由 ENABLE_NVIDIA_API 宏控制，关闭时不参与编译。
- 算子按 cpu/ 与 nvidia/ 子目录组织，op.cpp 根据张量设备类型分发。
- 模型推理位于 src/models/qwen2/model.cpp，实现 KV-Cache 与逐 token 自回归生成；采样结果通过 D2H 拷贝读回。
- 天数平台与 NVIDIA 编译同一套 CUDA 源码，算子行为一致。