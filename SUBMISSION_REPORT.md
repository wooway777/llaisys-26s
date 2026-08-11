# LLAISYS 作业 #1–#4 提交与复现报告

- 测试模型：`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- 提交分支：`codex/assignments-1-4`

## 1. 完成内容

- 作业 #1：实现 Tensor 的 `load`、连续性判断、`view`、`permute`、`slice`、`contiguous`、`reshape` 和跨设备 `to`。
- 作业 #2：实现 CPU Argmax、Embedding、Linear、RMSNorm、RoPE、Self-Attention 和 SwiGLU，支持 f32/f16/bf16。
- 作业 #3：实现 C/C++ Qwen2 推理后端、safetensors 权重加载、Python ctypes 封装、KV Cache 和贪心解码。
- 作业 #4：实现 NVIDIA CUDA 与天数智芯 CoreX 两个实机验证平台；另实现 MetaX 后端代码，但尚无实机验证。

## 2. 平台支持状态

| 平台 | 构建开关 | 状态 | 验证结果 |
| --- | --- | --- | --- |
| Linux CPU | 默认 | 支持；本地 CI 预检 | fresh build/install、Runtime、Tensor、8 算子、两步 Qwen2 对拍通过；默认长生成见 CI 记录 |
| NVIDIA CUDA | `--nv-gpu=y` | 支持；实机验证通过 | RTX 3060 Laptop：Runtime、8 算子、默认 Qwen2 对拍全部通过 |
| 天数智芯 CoreX | `--corex-gpu=y` | 支持；实机验证通过 | 天垓 150 / BI-V150：Runtime、两步及默认长生成 Qwen2 对拍通过 |
| MetaX MXMACA | `--mx-gpu=y` | 已实现；未实机验证 | 当前没有 MetaX 设备(没有服务器处于可租用状态) |
| 摩尔线程 | 无 | 未实现 | 不在本次提交支持范围 |

作业 #4 的两个已验证平台为 NVIDIA 和天数智芯 CoreX。MetaX 作为额外后端保留，但其状态明确标记为“未实机验证”。

## 3. 验证环境

### 3.1 本地 WSL / NVIDIA

- WSL2 Ubuntu 22.04
- GCC/G++ 11.4.0
- Python 3.11.15（Conda 环境 `llaisys`）
- Xmake 3.0.9
- PyTorch 2.13.0、Transformers 5.14.1
- CUDA 13.0 / nvcc 13.0.88
- NVIDIA GeForce RTX 3060 Laptop GPU，12 GiB，Compute Capability 8.6

### 3.2 天数智芯

- GPU：Iluvatar BI-V150（天垓 150），32 GB
- CoreX SDK：4.4.0，`/usr/local/corex -> /usr/local/corex-4.4.0/`
- CoreX clang：18.1.8（CoreX 4.4.0）
- 厂商 PyTorch：2.7.1
- `torch.cuda.is_available() == True`，设备数量为 1

## 4. CI 本地复现流程

### 4.1 构建与安装

```bash
xmake
xmake install

cd python
pip install .
cd ..
```

### 4.2 Assignment-0：Runtime

```bash
python test/test_runtime.py --device cpu
```

### 4.3 Assignment-1：Tensor

```bash
python test/test_tensor.py
```

### 4.4 Assignment-2：CPU 算子

```bash
python test/ops/add.py
python test/ops/argmax.py
python test/ops/embedding.py
python test/ops/linear.py
python test/ops/rms_norm.py
python test/ops/rope.py
python test/ops/self_attention.py
python test/ops/swiglu.py
```

### 4.5 Assignment-3：CPU 推理

命令为：

```bash
python test/test_infer.py \
  --model /home/k/llaisys/model/DeepSeek-R1-Distill-Qwen-1.5B \
  --test
```

两步快速检查命令为：

```bash
python test/test_infer.py \
  --model /home/k/llaisys/model/DeepSeek-R1-Distill-Qwen-1.5B \
  --max_steps 2 --test
```

## 5. CI 预检结果

| 阶段 | 命令/范围 | 结果 | 说明 |
| --- | --- | --- | --- |
| 静态检查 | `git diff --check` | 通过 | 无空白错误 |
| Python 语法 | `python -m compileall -q python/llaisys test` | 通过 | 无语法错误 |
| Ubuntu Build | `xmake` | 通过 | fresh 目录，`build ok`，约 3.57 秒 |
| Ubuntu Install | `xmake install` | 通过 | `install ok!` |
| Python Install | `pip install ./python` | 通过 | wheel 构建、安装成功 |
| Assignment-0 | CPU Runtime | 通过 | 发现 1 个 CPU device |
| Assignment-1 | Tensor | 通过 | load/view/permute/slice 全部通过 |
| Assignment-2 | 8 个 CPU 算子 | 通过 | f32/f16/bf16 及大尺寸用例全部通过 |
| Assignment-3 快速检查 | 本地模型、`--max_steps 2 --test` | 通过 | Hugging Face 与 LLAISYS token 完全一致；覆盖 Prefill 和 KV Cache 增量路径 |
| Assignment-3 workflow 原命令 | 无 `--model` | 环境阻塞 | WSL 无法连接 Hugging Face，下载前即出现 `Network is unreachable`，未进入模型测试 |
| Assignment-3 默认长生成 | 本地模型、默认 128 上限 | 本地未完成 | 前台运行约 904 秒后达到外层执行时限，期间未报告 traceback；后续后台任务未留下有效日志，因此不记为通过 |

两步 CPU 对拍 token：

```text
[151646, 151644, 15191, 525, 498, 30, 151645, 151648, 198, 91786, 0]
```

CPU 两步生成时间：Hugging Face 约 0.96 秒，LLAISYS CPU 约 43.65 秒。该时间不包含权重加载。


## 6. NVIDIA 复现与结果

### 6.1 构建

```bash
export XMAKE_ROOT=y
export CUDA_HOME="$CONDA_PREFIX"

xmake f -c -m release --nv-gpu=y \
  --cc=/usr/bin/gcc --cxx=/usr/bin/g++ --ld=/usr/bin/g++ \
  --cuda="$CONDA_PREFIX"
xmake -r -j4
xmake install
python -m pip install --no-deps -e ./python/
```

### 6.2 测试

```bash
python test/test_runtime.py --device nvidia
python test/ops/add.py --device nvidia
python test/ops/argmax.py --device nvidia
python test/ops/embedding.py --device nvidia
python test/ops/linear.py --device nvidia
python test/ops/rms_norm.py --device nvidia
python test/ops/rope.py --device nvidia
python test/ops/self_attention.py --device nvidia
python test/ops/swiglu.py --device nvidia
python test/test_infer.py \
  --model model/DeepSeek-R1-Distill-Qwen-1.5B \
  --test --device nvidia
```

结果：Runtime、8 个算子和默认长生成端到端对拍全部 `Test passed!`。Hugging Face 与 LLAISYS 输出 token 完全一致；本次记录中生成耗时分别约 3.64 秒和 1.56 秒。

## 7. 天数智芯 CoreX 复现与结果

### 7.1 环境检查

```bash
ls -ld /usr/local/corex
/usr/local/corex/bin/clang++ --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 7.2 构建

```bash
export XMAKE_ROOT=y
export COREX_HOME=/usr/local/corex
export LD_LIBRARY_PATH="$COREX_HOME/lib64:${LD_LIBRARY_PATH:-}"

xmake f -c -m release --corex-gpu=y \
  --cc=/usr/bin/gcc --cxx=/usr/bin/g++ --ld=/usr/bin/g++
xmake -r -j4
xmake install
python -m pip install --no-deps -e ./python/
```

### 7.3 测试

```bash
python test/test_runtime.py --device corex
python test/test_infer.py \
  --model model/DeepSeek-R1-Distill-Qwen-1.5B \
  --max_steps 2 --test --device corex
python test/test_infer.py \
  --model model/DeepSeek-R1-Distill-Qwen-1.5B \
  --test --device corex
```

结果：

- Runtime：发现 1 个 CoreX device，测试通过。
- 两步推理：Hugging Face 与 LLAISYS token 完全一致，`Test passed!`；耗时约 1.06 秒与 0.04 秒。
- 默认长生成：两侧完整 token 序列一致，最终 token 为 EOS `151643`，`Test passed!`；耗时约 2.83 秒与 1.34 秒。
- 默认长生成共输出 90 个 token（包含输入模板），在达到 128 个新 token 上限前因 EOS 正常结束。