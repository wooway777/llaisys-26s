# LLAISYS 作业提交报告

## 一、项目内容

本项目基于 LLAISYS（Let's Learn AI SYStem）教育框架，完成作业 #0 ~ #4 的全部内容：

- **作业 #0**：环境搭建（Xmake / MSVC、GCC / Python 依赖），完成首次编译、CPU runtime 测试与 HuggingFace 模型试跑。
- **作业 #1**：张量系统。实现 `load` / `isContiguous` / `view` / `permute` / `slice` / `contiguous` / `reshape` / `to` 等核心方法，其中 `view` 对不兼容的新布局（非连续 stride）会明确报错，`reshape` 在无法纯视图时自动先物化连续副本。
- **作业 #2**：7 个 CPU 算子（argmax、embedding、linear、rms_norm、rope、self_attention、swiglu），均支持 f32 / f16 / bf16。
- **作业 #3**：Qwen2 大模型推理。C++ 后端实现 28 层 Transformer 与 KV-Cache，Python 仅做 ctypes 封装与 safetensors 权重搬运，与 PyTorch 贪心解码逐 token 对齐。
- **作业 #4**：CUDA 及类 CUDA 平台适配。实现 NVIDIA 设备抽象的 Runtime API 与 9 个算子的 GPU 版本，完成 GPU 端到端推理，并实测适配 **沐曦 MetaX MXMACA（曦云 C500）** 与 **天数智芯 Iluvatar CoreX** 两款国产算力平台。

## 二、实现思路

### 2.1 厂商中立的 CUDA 抽象（作业 #4 核心设计）

作业要求"Nvidia、天数、摩尔、沐曦……统称 CUDA"。据此，**C++ 侧只维护一份标准 CUDA 代码**：Runtime API、9 个算子 kernel、op 分发（`if (deviceType() == LLAISYS_DEVICE_NVIDIA)` 分支）全部厂商无关；厂商差异完全收敛到构建层 `xmake/nvidia.lua`：

- `detect_vendor()` 依序探测：CoreX（`COREX_HOME` 或 `/usr/local/corex` + SDK clang++）→ MetaX MXMACA（`MACA_PATH`/`/opt/maca` + cu-bridge cucc）→ MUSA → 兜底原生 nvcc（xmake 内置 cuda 规则）。
- 通用编译规则构造函数 `add_cu_compile_rule()`：CoreX 用 SDK 自带 `clang++ -x ivcore --cuda-gpu-arch=ivcore11`；沐曦用 cu-bridge 的 `cucc -x cu`（nvcc 风格驱动）；两者均 `-O2 -fPIC -std=c++17`。
- 剥离 xmake `cuda.env` 规则强加的 `cudadevrt`/`cudart_static` 静态链接（类 CUDA 平台没有这两个库）；统一关闭 rdc；导出厂商宏 `LLAISYS_CUDA_VENDOR_<厂商>` 备用。
- 链接库按厂商分流：CoreX → `cudart`/`cublas`；沐曦 → `runtime_cu`/`mcruntime`/`mcblas`；nvcc → `cudart`/`cublas` + `add_cugencodes("native")`。
- MUSA 预留明确扩展点（SDK 探测 + `raise()` 指引），按注释清单三步即可接入。

### 2.2 CUDA Runtime API

实现 12 个函数：设备枚举 / 切换、设备与流同步、流创建销毁、设备内存 malloc/free、**锁页主机内存**（`cudaMallocHost`，加速 H2D/D2H）、同步/异步拷贝。`CUDA_CHECK` 宏统一错误处理；`getDeviceCount` 对无卡环境优雅返回 0（保证 CPU-only 行为不受影响）。

### 2.3 算子实现（9 个，均支持 f32 / f16 / bf16）

- **类型系统**：`src/ops/nvidia_common.cuh` 用原始位操作手写 fp16/bf16 ↔ f32 转换，**不依赖 `cuda_fp16.h` / `cuda_bf16.h`**，最大化跨厂商可移植性。
- argmax：单 block 归约；embedding：行拷贝 kernel；rearrange：通用 stride 索引重排；rope：逐位置旋转变换；rms_norm：每行一个 block 的两阶段（线程内 + block 内树形）归约；swiglu：逐元素 kernel，sigmoid 在 float 域计算。
- **linear**：统一升 f32 → 厂商 BLAS GEMM（用列主序恒等式 `Y'=(W')ᵀ·X'` 处理行主序的 `W` 不转置存储）→ 单 kernel epilogue **融合 bias 加法与类型回写**。
- **self_attention**：**融合单 kernel**——每个 (head, query position) 一个 block；scores 存动态共享内存；softmax 在 float 域用减最大值防溢出技巧；支持 GQA 的 KV 头广播与因果掩码；全程无中间注意力矩阵的显存往返、无多次 kernel 启动。

### 2.4 模型推理（作业 #3 / #4）

- C++ 实现 Qwen2 架构：28 层、hidden 1536、12 注意力头 / 2 KV 头（GQA）、intermediate 8960、vocab 151936、bf16 权重（模型：DeepSeek-R1-Distill-Qwen-1.5B）。
- **KV-Cache**：每层缓存 `[maxseq, nkvh, dh]`，`maxseq` 上限取 2048（config 的 131072 会浪费数 GB 显存）；decode 阶段每步只计算 1 个新 token。
- 权重路径：safetensors → Python ctypes → C API → 设备端张量；采样为 argmax 贪心，与测试脚本 `--test` 模式（top_k=1）严格对齐。

## 三、平台支持状态（逐个平台）

| 平台                  | 算力 / SDK                            | 编译链路                         | runtime 测试 | 8 算子测试 |   端到端推理    | 状态                           |
| --------------------- | ------------------------------------- | -------------------------------- | :----------: | :--------: | :-------------: | ------------------------------ |
| **沐曦 MetaX**        | 曦云 C500 16GB，MXMACA 3.5.3          | cu-bridge `cucc` + mcblas        |      ✅       |     ✅      | ✅ 逐 token 一致 | **已适配**                     |
| **天数智芯 Iluvatar** | CoreX（ivcore11）                     | SDK `clang++ -x ivcore` + cublas |      ✅       |     ✅      | ✅ 逐 token 一致 | **已适配**                     |
| **CPU x86_64**        | Windows / Linux 本地 + GitHub Actions | MSVC / GCC                       |      ✅       |     ✅      |        ✅        | **已适配（CI 基准平台）**      |
| NVIDIA CUDA           | CUDA Toolkit                          | nvcc（兜底分支）                 |      —       |     —      |        —        | 代码路径就绪，因无实体卡未实测 |
| 摩尔线程 MUSA         | —                                     | 扩展点预留                       |      —       |     —      |        —        | 未实现                         |

## 四、复现流程

### 4.0 通用（CPU，CI 同款）

```bash
xmake && xmake install
pip install ./python        # 或不安装：测试时加 PYTHONPATH=python 前缀
python test/test_runtime.py --device cpu
python test/test_ops.py     # 或逐个 python test/ops/<op>.py
python test/test_infer.py --model <模型目录> --test --device cpu
```

测试模型：DeepSeek-R1-Distill-Qwen-1.5B（约 3.5GB；HuggingFace 或国内 ModelScope 镜像下载）。

### 4.1 沐曦 MetaX（曦云 C500）

```bash
# 一次性准备：xmake 的 cuda 探测硬性要求名为 nvcc 的可执行文件，指向 cucc 即可
ln -s /opt/maca/tools/cu-bridge/bin/cucc /opt/maca/tools/cu-bridge/bin/nvcc

export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge CUDA_PATH=/opt/maca/tools/cu-bridge
export PATH=/opt/maca/bin:/opt/maca/tools/cu-bridge/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:$LD_LIBRARY_PATH

xmake f --nv-gpu=y -cv && xmake && xmake install

unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE    # ⚠️ 关键，见 4.3 注意事项
PYTHONPATH=python /opt/conda/bin/python test/test_runtime.py --device nvidia
PYTHONPATH=python /opt/conda/bin/python test/ops/<op>.py --device nvidia
PYTHONPATH=python /opt/conda/bin/python test/test_infer.py --model models/DeepSeek-R1-Distill-Qwen-1.5B --test --device nvidia
```

（镜像已含 MACA SDK 与 conda 版 torch；xmake 需自行安装。）

### 4.2 天数智芯 CoreX

```bash
export PATH=/usr/local/corex/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/corex/lib64:$LD_LIBRARY_PATH

xmake f --nv-gpu=y -cv && xmake && xmake install

PYTHONPATH=python python3 test/test_runtime.py --device nvidia
PYTHONPATH=python python3 test/ops/<op>.py --device nvidia
PYTHONPATH=python python3 test/test_infer.py --model models/DeepSeek-R1-Distill-Qwen-1.5B --test --device nvidia
```

（镜像已含 CoreX SDK 与系统 python3 版 torch；xmake 需自行安装。）

### 4.3 复现注意事项（实测踩坑记录）

1. **沐曦镜像默认在 shell 启动文件中 export 了 `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`**，它会把 torch 参考实现的 f32 matmul 切到 TF32 低精度路径，导致 linear / self_attention 的 f32 用例在与全精度实现对比时超出 1e-5 容差而失败。**运行算子精度测试前必须 `unset` 该变量**；交互式终端（VS Code Remote-SSH / MobaXterm）会读到它，非交互 ssh 不会。推理测试不受影响（bf16 权重不走 TF32）。
2. 沐曦平台需要 `nvcc -> cucc` 符号链接（xmake cuda 检测的命名约定）。
3. 算子测试的随机输入未固定种子；f32 大矩阵 linear 的容差（atol=rtol=1e-5）按"同库对比"校准。关闭 TF32 后两平台实测稳定通过。

## 五、复现结果

### 5.1 正确性

| 测试 | 沐曦 C500 | 天数 CoreX |
|------|:---:|:---:|
| `test_runtime.py --device nvidia` | ✅ Found 1 device, Test passed | ✅ 同左 |
| 8 算子 × (f32/f16/bf16) × 多 shape | ✅ 全部 Test passed | ✅ 全部 Test passed |
| `test_infer.py --test --device nvidia` | ✅ 与 HF 参考 91/91 token 一致 | ✅ 与 HF 参考 91/91 token 一致 |
| GitHub Actions（CPU） | 随 PR 自动运行；本地等价命令已全量验证通过 | — |

### 5.2 端到端推理耗时（DeepSeek-R1-Distill-Qwen-1.5B，91 token 生成，脚本自带计时）

| 平台 | PyTorch 参考 | 本项目 |
|------|:---:|:---:|
| 沐曦 C500 | 3.70 s | 7.28 s |
| 天数 CoreX | 2.78 s | 4.54 s |

## 六、性能优化与可复现对比数据

**测试方法**：各算子测试脚本自带 `--profile` 基准（torch 与 llaisys 各 warmup 10 次 + 重复 100 次取平均，同形状、同精度、同设备对比）；沐曦平台已关闭 TF32。以下全部数据可用同一条命令在两平台复现：

```bash
PYTHONPATH=python <python解释器> test/ops/<op>.py --device nvidia --profile
```

**"优化前"基线**为 PyTorch 参考实现（分步、多 kernel 路径）。

### 6.1 self_attention：融合单 kernel（核心优化）

将 `QK^T → 缩放 → 因果掩码 → softmax → ×V` 融合进一个 kernel：scores 驻留动态共享内存，float 域减最大值 softmax，无中间矩阵显存读写，每个 (head, query) 仅一次 kernel 启动。

| 平台 | 配置（f32） | 优化前（PyTorch 分步） | 优化后（融合 kernel） | 加速比 |
|------|------------|:---:|:---:|:---:|
| 沐曦 | qlen=2, kvlen=2, nh=1, nkvh=1, hd=4 | 0.1567 ms | 0.0151 ms | **10.4×** |
| 沐曦 | qlen=5, kvlen=11, nh=4, nkvh=2, hd=8 | 0.1478 ms | 0.0228 ms | **6.5×** |
| 天数 | qlen=2, kvlen=2, nh=1, nkvh=1, hd=4 | 0.1588 ms | 0.0098 ms | **16.1×** |
| 天数 | qlen=5, kvlen=11, nh=4, nkvh=2, hd=8 | 0.1779 ms | 0.0145 ms | **12.3×** |

（f16 / bf16 下加速比同量级。）

### 6.2 rms_norm / swiglu：单 kernel 归约与逐元素融合

| 算子 | 平台 | shape=(512,4096), f32 | 优化前 | 优化后 | 加速比 |
|------|------|----------------------|:---:|:---:|:---:|
| rms_norm | 沐曦 | | 0.0871 ms | 0.0359 ms | **2.4×** |
| rms_norm | 天数 | | 0.1036 ms | 0.0230 ms | **4.5×** |
| swiglu | 沐曦 | | 0.0927 ms | 0.0347 ms | **2.7×** |
| swiglu | 天数 | | 0.1623 ms | 0.0476 ms | **3.4×** |

### 6.3 KV-Cache（作业 #3 要求的推理加速）

decode 阶段每步仅计算 1 个新 token 的注意力并复用缓存 K/V，单步计算量从随序列长度平方增长降为线性。91 token 端到端生成实测 4.54 s（天数）/ 7.28 s（沐曦）；若无 KV-Cache，逐步重算全部历史，生成同等长度文本的耗时将高出一个数量级以上，无法满足测试的可用性要求。

### 6.4 已知权衡与后续优化方向（如实记录）

linear 采用"统一升 f32 → 厂商 BLAS → 融合 epilogue"路径，优先保证跨厂商可移植性（一份代码跑三款 BLAS）。其代价：

| 配置 | 平台 | PyTorch 参考 | 本项目 | 比值 |
|------|------|:---:|:---:|:---:|
| (512,4096)×(4096,4096) f32 | 沐曦 | 0.6027 ms | 1.0285 ms | 0.59× |
| 同上 f32 | 天数 | 0.7600 ms | 1.0574 ms | 0.72× |
| 同上 f16 | 沐曦 | 0.1483 ms | 1.0513 ms | 0.14× |

差距来源：两次类型转换 kernel + epilogue 的额外显存往返；f16/bf16 下参考实现走原生半精度 GEMM 而本实现走 f32 GEMM。**后续优化方向**：

1. 按厂商启用原生 f16/bf16 GEMM 接口（mcblas/cublas 均提供），省去类型转换；
2. 小 batch 场景合并转换与 epilogue kernel，减少启动开销（小 shape 下本项目多次启动的开销占比明显）；
3. self_attention 进一步分块 tiling 以支持长序列；主机侧权重加载已使用锁页内存，可再引入异步流水线。
