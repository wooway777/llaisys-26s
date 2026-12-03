# LLAISYS 作业 1–4 CI 测试与复现报告

> 测试日期：2026-08-12  
> 测试仓库：`wjia8591-dou/llaisys-26s`  
> 基线提交：`7740d46`  
> 作业 #4：NVIDIA + 天数平台

## 1. 结论

本机已完成 CPU 与 NVIDIA RTX 3060 的清理构建、安装、官方测试和补充边界测试。本地等价 CI 全部通过：

- 作业 #1：Tensor 的 load、view、permute、slice 全部通过。
- 作业 #2：8 个算子在 CPU 和 NVIDIA 上全部通过，覆盖 FP32、FP16、BF16。
- 作业 #3：DeepSeek-R1-Distill-Qwen-1.5B CPU 完整推理通过，输出 token 与 Hugging Face 基准一致。
- 作业 #4：NVIDIA Runtime、8 个 CUDA 算子及 NVIDIA 完整模型推理通过；天数 BI-V150/CoreX 4.4.0 已完成真机 clean build、动态链接、Runtime、Tensor 和 8 算子三精度及边界验证。CoreX Qwen2 权重仍在下载，因此模型 smoke test 暂为 `PENDING`。

注意：上述结论是本地复现结果。仓库的 GitHub Actions 只有在提交并推送分支或创建 Pull Request 后才会触发；当前尚未推送，所以不能把本地结果表述为 GitHub 托管 CI 已通过。

## 2. 测试环境

| 项目 | 本次环境 |
|---|---|
| 系统 | WSL2 Ubuntu 26.04，x86_64 |
| 构建用户 | `llaisys-build`（不以 root 运行 Xmake） |
| Xmake | v3.0.7+20260214 |
| C++ 编译器 | GCC 15.2.0 |
| CUDA Toolkit | 12.4 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，12 GiB，Compute Capability 8.6 |
| NVIDIA 驱动 | 552.22 |
| CPU Python | 3.14.4 |
| CUDA Python | 3.12.13 |
| CUDA PyTorch | 2.6.0+cu124，`torch.cuda.is_available() == True` |
| 模型 | DeepSeek-R1-Distill-Qwen-1.5B，339 个权重 |

WSL 中同时存在 Linux CUDA 驱动库和 WSL 映射驱动库时，本次测试需要：

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
```

## 3. 从零复现流程

以下命令均在 WSL 内以 `llaisys-build` 用户执行。不要在已经进入 WSL 的 shell 中再次运行 `wsl -d ...`；`wsl.exe` 是 Windows PowerShell/CMD 的命令。

### 3.1 进入仓库并检查环境

```bash
cd /home/llaisys-build/llaisys-26s

xmake --version
gcc --version
nvcc --version
/usr/lib/wsl/lib/nvidia-smi
```

检查 CUDA Python 环境：

```bash
.venv-cu124/bin/python --version
.venv-cu124/bin/python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY
```

预期最后两行分别为 `True` 和 RTX 3060 的设备名称。

### 3.2 CPU 清理构建与安装

```bash
cd /home/llaisys-build/llaisys-26s
xmake f -c --nv-gpu=n -m release -y
xmake -r -y
xmake install -y
ldd -r python/llaisys/libllaisys/libllaisys.so
```

本次结果：全部命令退出码为 0，`ldd -r` 未报告未解析符号。

### 3.3 作业 #1：Tensor

```bash
.venv/bin/python test/test_tensor.py
```

本次结果：通过，覆盖 load、view、permute、slice。

### 3.4 作业 #2：CPU 算子

```bash
for test_file in \
  test/ops/add.py \
  test/ops/argmax.py \
  test/ops/embedding.py \
  test/ops/linear.py \
  test/ops/rms_norm.py \
  test/ops/rope.py \
  test/ops/self_attention.py \
  test/ops/swiglu.py
do
  .venv/bin/python "$test_file" --device cpu || exit 1
done
```

本次结果：8/8 通过，覆盖 FP32、FP16、BF16。额外验证也通过：Linear 有/无 bias、`K=0`、`512x4096 @ 4096x4096`、FP16 消去场景；RMSNorm `65536x4`；Attention `qlen=1, kvlen=32769` 和 head dimension 257。

### 3.5 作业 #3：CPU 完整模型推理

```bash
.venv/bin/python test/test_infer.py \
  --model /home/llaisys-build/DeepSeek-R1-Distill-Qwen-1.5B \
  --device cpu \
  --test
```

本次结果：退出码 0，加载 339 个权重，LLAISYS 输出 token 与 Hugging Face 基准完全一致，显示 `Test passed!`。参考耗时：Hugging Face 约 14.69 秒，LLAISYS CPU 约 245.25 秒。

### 3.6 NVIDIA 清理构建与安装

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu

xmake f -c --nv-gpu=y -m release -y
xmake -r -y
xmake install -y
ldd -r python/llaisys/libllaisys/libllaisys.so
```

本次结果：退出码 0，Xmake 检测到 CUDA 12.4，CUDA device-link 成功，动态库未报告未解析符号。

### 3.7 作业 #4：NVIDIA Runtime

```bash
.venv-cu124/bin/python test/test_runtime.py --device nvidia
```

本次结果：通过。发现 1 个 NVIDIA 设备；同步/异步内存传输及非法 device ID 检查通过。多 GPU 用例因机器只有一张 GPU 按设计跳过。

### 3.8 作业 #4：NVIDIA 算子

```bash
for test_file in \
  test/ops/add.py \
  test/ops/argmax.py \
  test/ops/embedding.py \
  test/ops/linear.py \
  test/ops/rms_norm.py \
  test/ops/rope.py \
  test/ops/self_attention.py \
  test/ops/swiglu.py
do
  .venv-cu124/bin/python "$test_file" --device nvidia || exit 1
done
```

本次结果：8/8 通过，覆盖 FP32、FP16、BF16。

再运行独立 NumPy/CUDA 边界验证：

```bash
.venv-cu124/bin/python test/test_cuda_numpy.py
```

本次结果：

```text
eight_ops_and_boundaries_f32: PASS
eight_ops_and_boundaries_f16: PASS
eight_ops_and_boundaries_bf16: PASS
long_attention_32769_f32: PASS
long_attention_32769_f16: PASS
long_attention_32769_bf16: PASS
linear_f16_cancellation_7008: PASS
add_grid_stride_16776961: PASS
CUDA_NUMPY_VALIDATION: PASS
```

### 3.9 作业 #4：NVIDIA 完整模型推理

```bash
.venv-cu124/bin/python test/test_infer.py \
  --model /home/llaisys-build/DeepSeek-R1-Distill-Qwen-1.5B \
  --device nvidia \
  --test
```

本次结果：退出码 0，加载 339 个权重，LLAISYS 输出 token 与 Hugging Face 基准逐项一致，显示 `Test passed!`。本次耗时为 Hugging Face 约 2.20 秒、LLAISYS NVIDIA 约 1.85 秒。

### 3.10 最终质量检查

```bash
git diff --check
.venv-cu124/bin/python -m compileall -q python test
```

本次结果：两项均退出码 0；无 diff 空白错误，Python 文件语法检查通过。

## 4. 天数智芯 CoreX 实机复现

### 4.1 实测环境

| 项目 | 天数服务器实测值 |
|---|---|
| 实例 | 天数 150，单卡 32 GB |
| GPU | Iluvatar BI-V150，32768 MiB |
| CoreX / IX-ML | 4.4.0 |
| 驱动 | 4.4.0 |
| CUDA-compatible API | 10.2 |
| CoreX 编译器 | Clang 18.1.8（CoreX 4.4.0） |
| GCC | Ubuntu GCC 13.3.0 |
| Xmake | 2.8.7+HEAD.da27927 |
| Python | 3.12.3 |
| 工作目录 | `/data/llaisys-workspace/llaisys-26s-corex-run` |
| 日志目录 | `/data/llaisys-workspace/corex-test-logs` |

设备和工具链探测：

```bash
timeout 6 /usr/local/corex/bin/ixsmi -l || test $? -eq 124
/usr/local/corex/bin/clang++ --version
xmake --version
find -L /usr/local/corex -maxdepth 3 \
  \( -name 'libcudart.so*' -o -name 'libcublas.so*' \) -print
```

本次探测到 1 张 BI-V150；`libcudart.so.10.2` 和 `libcublas.so.10` 均位于 `/usr/local/corex/lib64`。项目继续使用 `LLAISYS_DEVICE_NVIDIA` 和 `--device nvidia` 表示 CUDA-compatible 后端，但实际硬件为天数 BI-V150。

### 4.2 环境设置

每次重新登录服务器执行：

```bash
cd /data/llaisys-workspace/llaisys-26s-corex-run
. .venv-corex/bin/activate

export XMAKE_ROOT=y
export CUDA_PATH=/usr/local/corex
export COREX_PATH=/usr/local/corex
export PATH=/root/.local/bin:/usr/local/corex/bin:$PATH
export TORCH_LIB="$PWD/.venv-corex/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$TORCH_LIB:/usr/local/corex/lib64:/usr/local/corex/lib"
set -o pipefail
```

`TORCH_LIB` 排在 CoreX 库之前，是为了避免 CPU PyTorch 加载 CoreX 中同名但 ABI 不匹配的 `libc10`/`libtorch`；LLAISYS 仍从后续路径加载 CoreX 的 `libcudart` 和 `libcublas`。

### 4.3 CoreX clean build 与动态链接

Xmake 2.8.7 的 clean 与 configure 分开运行：

```bash
xmake clean -a -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/01-clean.log

xmake f -y --nv-gpu=y -m release \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/02-configure.log

xmake -r -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/03-build.log

xmake install -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/04-install.log

ldd -r python/llaisys/libllaisys/libllaisys.so \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/05-ldd.log
```

实测结果：`PASS`。Xmake 检测到 `/usr/local/corex`，编译了 CoreX `libcudadevrt.a` 兼容目标、Runtime、Qwen2 和 8 个 GPU 算子，最终 `build ok, spent 16.767s`。`libllaisys.so` 正确链接到 CoreX 的 `libcublas.so.10` 与 `libcudart.so.10.2`；`ldd -r` 无 `not found` 和 `undefined symbol`。

### 4.4 作业 #1 Tensor（CoreX 服务器）

Tensor 官方测试使用 CPU PyTorch 作为参考：

```bash
python test/test_tensor.py \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/06-assignment1-tensor.log
echo "TENSOR_EXIT=${PIPESTATUS[0]}"
```

实测结果：`PASS`，退出码 0；load、view、permute、slice 全部通过。

### 4.5 作业 #4 CoreX Runtime

```bash
python test/test_runtime.py --device nvidia \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/07-corex-runtime.log
echo "RUNTIME_EXIT=${PIPESTATUS[0]}"
```

实测结果：`PASS`。发现 1 个设备；同步/异步 H2D、D2D、D2H 与非法设备编号保护通过。多 GPU Context 测试因实例只有一张卡按设计跳过。

### 4.6 作业 #2/#4 CoreX 算子与边界测试

服务器没有 CoreX-compatible PyTorch，因此使用仓库中的 NumPy/ml_dtypes 独立参考测试，不把 CPU-only PyTorch 当作 CoreX GPU 参考端：

```bash
python test/test_cuda_numpy.py \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/08-corex-numpy-full.log
echo "CUDA_NUMPY_EXIT=${PIPESTATUS[0]}"
```

实测结果：`PASS`，完整输出如下：

```text
eight_ops_and_boundaries_f32: PASS
eight_ops_and_boundaries_f16: PASS
eight_ops_and_boundaries_bf16: PASS
long_attention_32769_f32: PASS
long_attention_32769_f16: PASS
long_attention_32769_bf16: PASS
linear_f16_cancellation_7008: PASS
add_grid_stride_16776961: PASS
CUDA_NUMPY_VALIDATION: PASS
```

该测试覆盖 add、argmax、embedding、linear、rms_norm、rope、self_attention、swiglu 的 FP32/FP16/BF16，并覆盖 `KV=32769` 长序列 Attention、FP16 Linear 消去、大网格 Add、`K=0` Linear、65536 行 RMSNorm 和 value dimension 257 的 GQA。

### 4.7 作业 #3/#4 CoreX Qwen2 推理

模型下载目录：

```text
/data/models/DeepSeek-R1-Distill-Qwen-1.5B
```

模型下载完成后执行不依赖厂商 PyTorch 的固定 token smoke test：

```bash
python test/test_gpu_infer_smoke.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/18-assignment3-corex-qwen2.log
echo "ASSIGNMENT3_COREX_EXIT=${PIPESTATUS[0]}"
```

预期加载 339 个权重，前两个生成 token 为 `[91786, 0]`，并显示 `NVIDIA_QWEN2_SMOKE: PASS`。截至本报告更新时，权重下载因 Hugging Face Xet/CAS 返回 401 后正在改用普通 HTTP 断点续传，因此本项状态为 `PENDING`，不能提前记为通过。

若服务器后续安装了能识别 CoreX 的厂商 PyTorch 和 Transformers，可再运行官方 Hugging Face 对照：

```bash
python test/test_infer.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B \
  --device nvidia --test
```

只有日志明确出现 `Test passed!` 才将官方 CoreX 推理状态改为 `PASS`。

### 4.8 CoreX 当前实测汇总

| CoreX 项目 | 状态 | 实测结果 |
|---|---:|---|
| BI-V150 设备发现 | PASS | 1 卡，32768 MiB |
| CoreX clean build | PASS | Clang 18.1.8 / Xmake 2.8.7，16.767 秒 |
| 安装与 `ldd -r` | PASS | CoreX cudart/cublas 正确解析，无未定义符号 |
| Tensor | PASS | load/view/permute/slice，退出码 0 |
| Runtime | PASS | 同步/异步复制及非法设备检查通过 |
| 8 算子三精度 | PASS | FP32/FP16/BF16 全部通过 |
| 长序列和大网格边界 | PASS | KV=32769、16776961 元素 Add 等通过 |
| Qwen2 smoke | PENDING | 模型权重下载尚未完成 |
| 官方 `test_infer.py` | NOT RUN | 当前无 CoreX-compatible PyTorch/Transformers |

## 5. CI 项目与结果汇总

| 项目 | 后端 | 本次状态 | 结果摘要 |
|---|---|---:|---|
| 清理构建、安装、动态链接 | CPU | PASS | Release 构建成功，无未解析符号 |
| Assignment-0 Runtime | CPU | PASS | 设备发现及内存接口通过 |
| Assignment-1 Tensor | CPU | PASS | load/view/permute/slice 通过 |
| Assignment-2 8 个算子 | CPU | PASS | FP32/FP16/BF16 全通过 |
| Assignment-3 Qwen2 推理 | CPU | PASS | 339 权重，token 完全一致 |
| 清理构建、安装、device-link | NVIDIA | PASS | CUDA 12.4 / RTX 3060 |
| Assignment-0 Runtime | NVIDIA | PASS | 同步/异步传输通过；单卡环境 |
| Assignment-2 8 个算子 | NVIDIA | PASS | FP32/FP16/BF16 全通过 |
| CUDA 独立边界验证 | NVIDIA | PASS | 长序列、超大网格、FP16 消去均通过 |
| Assignment-3/4 Qwen2 推理 | NVIDIA | PASS | 339 权重，token 完全一致，约 1.85 秒 |
| CoreX clean build、安装、动态链接 | 天数 | PASS | BI-V150 / CoreX 4.4.0，`ldd -r` 无错误 |
| Assignment-0 Runtime | 天数 | PASS | 单卡同步/异步传输及非法设备检查通过 |
| Assignment-1 Tensor | 天数服务器 | PASS | load/view/permute/slice 通过 |
| Assignment-2 8 算子与边界 | 天数 | PASS | FP32/FP16/BF16、长序列和大网格通过 |
| Assignment-3/4 Qwen2 smoke | 天数 | PENDING | 等待模型权重下载完成 |
| 官方 `test_infer.py` | 天数 | NOT RUN | 无 CoreX-compatible PyTorch/Transformers |
| `git diff --check` / `compileall` | 通用 | PASS | 无格式错误和 Python 语法错误 |
| GitHub Actions 托管 CI | Windows/Ubuntu | PENDING | 需 push 或创建 PR 后触发 |

## 6. 支持平台及状态

| 平台 | 代码/构建支持 | 本轮实测状态 | 说明 |
|---|---:|---:|---|
| Linux / WSL x86_64 CPU | 是 | PASS | 作业 #1–3 和 CPU 算子完整通过 |
| NVIDIA CUDA（Linux/WSL） | 是 | PASS | RTX 3060、CUDA 12.4；Runtime、8 算子及完整推理通过 |
| 天数智芯 CoreX | 是 | 部分 PASS | BI-V150/CoreX 4.4.0 真机 build、Runtime、Tensor、8 算子三精度和边界测试通过；Qwen2 smoke 等待模型下载 |
| Windows x86_64 CPU | 是 | 待托管 CI | 工作流包含 `windows-latest`，但本轮未在 Windows 原生环境执行 |
| Ubuntu x86_64 CPU（GitHub-hosted） | 是 | 待托管 CI | 工作流包含 `ubuntu-latest`；本地 WSL 等价流程已通过，但托管任务尚未触发 |

## 7. 提交前检查清单

- [x] 作业 #1 本地测试通过
- [x] 作业 #2 CPU/NVIDIA 测试通过
- [x] 作业 #3 CPU 完整推理通过
- [x] 作业 #4 NVIDIA Runtime、算子、完整推理通过
- [x] 报告包含复现命令、实测结果和平台状态
- [x] 天数 CoreX 真机 clean build、Runtime、Tensor、8 算子及边界验证通过
- [ ] 天数 CoreX Qwen2 smoke（模型下载完成后执行）
- [ ] 提交分支并创建 Pull Request
- [ ] 等待 GitHub Actions 的 Ubuntu/Windows jobs 全部变绿

若 Pull Request 的 GitHub Actions 与本地结果不同，应以 Actions 日志为准，并在本报告中补充失败 job、原因、修复提交及重新运行结果。
