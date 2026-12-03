# 作业 #4：NVIDIA 与天数 CoreX 双平台复现报告

## 实现范围

- CUDA Runtime：设备枚举/切换/同步、stream、device/pinned-host memory、同步与异步 H2D/D2D/D2H。
- CUDA 算子：add、argmax、embedding、linear、rms_norm、rope、self_attention、swiglu，覆盖 FP32/FP16/BF16；linear 使用 cuBLAS。
- 构建：`xmake/nvidia.lua` 同时支持 NVIDIA nvcc 与 `/usr/local/corex/bin/clang++ -x ivcore`。
- 模型：Qwen2 权重、KV cache 与 GPU 算子调度。

## NVIDIA 本机环境

- NVIDIA GeForce RTX 3060 Laptop GPU，compute capability 8.6
- Windows/WSL 驱动 552.22
- CUDA Toolkit 12.4.131
- WSL 安装 Toolkit 后必须优先使用 WSL 驱动库：

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
```

## NVIDIA 复现流程

```bash
xmake f -c --nv-gpu=y -m release -y
xmake -r -y
xmake install -y
ldd -r python/llaisys/libllaisys/libllaisys.so
.venv/bin/python test/test_runtime.py --device nvidia
.venv/bin/python test/test_cuda_numpy.py
.venv/bin/python test/test_gpu_infer_smoke.py \
  --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B
```

## NVIDIA 本机结果

- clean CUDA build、device-link、共享库链接和安装通过；`ldd -r` 无未解析符号。
- Runtime 同步/异步 H2D、D2D、D2H 与非法设备编号测试通过。
- NumPy 独立参考验证通过：8 算子 × FP32/FP16/BF16。
- KV=32,769 attention 三精度通过；FP16 cancellation linear 精确得到 7008。
- 超大 add 16,776,961 元素 grid-stride 边界通过。
- Qwen2 GPU smoke 通过：加载 339 权重，前两步生成 `[91786, 0]`，与 CPU/Hugging Face 参考一致。
- 官方 `test/ops/*.py --device nvidia` 夹具要求 CUDA-enabled PyTorch。本机使用 CPU-only PyTorch 复现 CPU CI，因此夹具在创建参考张量时停止；LLAISYS kernel 未失败。等价且边界覆盖更强的 `test_cuda_numpy.py` 已通过。

## 天数 CoreX 复现流程

```bash
export CUDA_PATH=/usr/local/corex
xmake clean -a -y
xmake f -y --nv-gpu=y -m release
xmake -r -y
xmake install -y
ldd -r python/llaisys/libllaisys/libllaisys.so
python test/test_cuda_numpy.py
```

## 平台状态

| 平台 | 环境 | 状态 |
| --- | --- | --- |
| NVIDIA | RTX 3060 Laptop, CUDA 12.4 | 本机 build/runtime/8 箎子三精度及边界测试通过 |
| 天数智芯 | CoreX 4.4 CUDA-compatible | 构建路径与 kernels 已支持；参考 BI-V150 实机 clean build/runtime/8 算子/Qwen2 通过；本机无该硬件，未重新实测 |
| Linux CPU | GCC 15 / PyTorch CPU | 官方 Runtime/Tensor/8 算子通过 |
| Windows CPU | MSVC/GitHub runner | 代码支持，等待 fork 推送触发 CI |

## 已知限制

- 本机仅一张 GPU，多 GPU Context 路径未实测。
- 天数自动识别依赖 `/usr/local/corex`，升级 CoreX/Xmake 后应重新验证工具链参数。
- CUDA-enabled build 下创建大型 CPU 模型会使用 pinned host storage，可能受 WSL 锁页内存限制；CPU 作业 #3 使用 CPU-only build 验证。
