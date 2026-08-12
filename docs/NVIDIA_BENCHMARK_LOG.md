# NVIDIA 后端使用说明与跑分记录

本文档用于记录 llaisys 框架 NVIDIA（CUDA）后端的使用方式，以及每次跑分数据与优化过程。

---

## 1. 环境与构建

### 1.1 编译与安装
仓库根目录执行：

```bash
rm -rf .xmake                       # 清掉旧构建缓存（切换后端时务必做）
xmake f --nv-gpu=y -cv --root       # 配置：开启 NVIDIA 后端
xmake        --root                 # 编译 libllaisys.so
xmake install --root                # 安装到本地（Python 包路径）
```

> 关键开关：`--nv-gpu=y` 会触发 `xmake.lua` 里的 `add_defines("ENABLE_NVIDIA_API")`，
> 把 `src/device/nvidia/*.cu` 编进库，并在 `runtime_api.cpp` 的设备工厂里启用 NVIDIA 分支。
> MetaX 后端与之同构，由 `--mx-gpu=y` 控制，互不冲突。

### 1.2 跑推理对比

```bash
PYTHONPATH=/data/llaisys/python /data/venv/bin/python test/test_infer.py \
    --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B/ \
    --test --device nvidia
```

参数说明：
- `--model`：本地模型目录（DeepSeek-R1-Distill-Qwen-1.5B）
- `--test`：开启确定性对比模式（top_p=1.0, top_k=1, temperature=1.0，全 greedy），
  llaisys 输出的 token 序列必须与 HF 参考逐 token 相同，否则 `assert` 失败
- `--device nvidia`：指定 llaisys 后端；HF 参考模型也会被放到对应 torch device
- `--max_steps`：生成 token 数上限，默认 128

输出格式：
```
=== Answer ===          # HF 参考结果 + 耗时
=== Your Result ===     # llaisys 结果 + 耗时
Test passed!            # token 序列一致则通过
```

---

## 2. 跑分记录

> 模型：DeepSeek-R1-Distill-Qwen-1.5B
> Prompt：`"Who are you?"`
> 模式：`--test`（greedy，确定性）
> max_steps=128

| 序号 | 日期 | 后端 | HF 耗时 | llaisys 耗时 | 加速比 | 通过 | 变更说明 |
|---|---|---|---|---|---|---|---|
| 1 | 2026-08-12 | nvidia | 2.08 s | 34.01 s | 0.06×（慢 16.4×） | ✅ | 基线：NVIDIA 后端首次跑通，token 序列与 HF 完全一致 |

---

## 3. 优化记录

### 2026-08-12 · 基线建立
**目标**：让 NVIDIA 后端跑通 DeepSeek-R1-Distill-Qwen-1.5B 推理，输出与 HF 严格一致。

**结果**：
- ✅ 正确性：token 序列与 HF 完全相同（`Test passed!`）
- ⚠️ 性能：llaisys 34.01 s vs HF 2.08 s，**慢约 16 倍**

**输出样例**（双方一致）：
```
<｜User｜>Who are you?<｜Assistant｜>

Greetings! I'm DeepSeek-R1, an artificial intelligence assistant created by DeepSeek. I'm at your service and would be delighted to assist you with any inquiries or tasks you may have.
```

---

### 2026-08-12 · nsys profiling 定位瓶颈

**目标**：用 NVIDIA Nsight Systems 抓一次完整推理轨迹，定位 34 s 耗时的真实瓶颈，区分 CPU/Driver 开销与 GPU Kernel 开销。

**测量方法**：

```bash
nsys profile \
    --trace=cuda,nvtx,osrt \
    --output=llaisys_profile \
    --stats=true \
    /data/venv/bin/python test/test_infer.py \
        --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B/ \
        --test --device nvidia --max_steps 32
```

- `--trace=cuda,nvtx,osrt`：抓 CUDA API/Kernel、NVTX 区间、OS 运行时调用
- `--stats=true`：终端直接打印汇总表（`cuda_api_sum` / `cuda_gpu_kern_sum` / `cuda_gpu_mem_time_sum` 等），无需 GUI
- `--max_steps 32`：只跑 32 个 token，快速拿结果（瓶颈占比不会因步数变化而失真）

> 注：本节所有数据都来自 `--max_steps 32` 的 run，绝对耗时与第 2 节 128 步的 34 s 不直接可比，
> 但比例关系（哪个 kernel / 哪个 API 占大头）具有代表性。

**测量结果**：

(1) CUDA API 总耗时（`cuda_api_sum`，CPU 端阻塞视角）

| API | 总耗时 | 调用次数 | 占比 |
|---|---|---|---|
| `cudaFree` | 7.626 s | 8,716 | 64.2% |
| `cudaMemcpyAsync` | 2.323 s | 644 | 19.6% |
| `cudaMemcpy` | 0.657 s | 4,019 | 5.5% |
| `cuLibraryLoadData` | 0.421 s | 38 | 3.5% |
| `cudaMalloc` | 0.407 s | 8,749 | 3.4% |
| `cudaLaunchKernel` | 0.312 s | 51,732 | 2.6% |
| `cudaMemGetInfo` | 0.116 s | 1 | 1.0% |

(2) GPU Kernel 实际执行耗时（`cuda_gpu_kern_sum`，GPU 视角）

| Kernel | 总耗时 | 调用次数 | 单次平均 | 占 GPU 总耗时 |
|---|---|---|---|---|
| `self_attention_kernel` | 5.802 s | 896 | 6.47 ms | 74.5% |
| `linear_kernel` | 1.676 s | 6,304 | 0.266 ms | 21.5% |
| `rms_norm_kernel` | 0.172 s | 1,824 | 94.4 µs | 2.2% |
| cuBLAS `gemvx::kernel`（HF 参考侧） | 0.052 s + 0.020 s | 3,504 + 868 | — | <1% |
| `argmax_kernel` | 0.0049 s | 32 | 154 µs | 0.1% |
| `rope_kernel` | 0.0024 s | 1,792 | 1.36 µs | <0.1% |
| `add_kernel` / `swiglu_kernel` / `embedding_kernel` | 各 <0.003 s | — | — | <0.1% |

(3) 显存拷贝（`cuda_gpu_mem_time_sum` / `cuda_gpu_mem_size_sum`）

| 方向 | 总耗时 | 次数 | 总量 |
|---|---|---|---|
| Host→Device | 1.315 s | 747 | 7108 MB |
| Device→Device | 0.0030 s | 3,816 | 27.5 MB |
| Device→Host | 0.000043 s | 100 | 0.001 MB |


**观察与分析**：

1. **真正的瓶颈是 `cudaFree` / `cudaMalloc`，而不是 kernel 本身。**
   `cudaFree` 占了 CPU 侧 CUDA API 时间的 64.2%，调用 8,716 次；`cudaMalloc` 又 8,749 次。两者合计 ~8 s，
   都是同步阻塞调用，会打断 CPU→GPU 的命令流水线。
   根因：`Qwen2::forward` 每层每个 op 都在 `createTensor`（`q/k/v/h/gate/up/down/fused/residual` 等），
   临时 tensor 出作用域就 `cudaFree`，每步每层都重复一遍。
   → 32 步 × 28 层 × 多个临时 tensor ≈ 8k+ 次分配/释放。

2. **GPU 端，`self_attention_kernel` + `linear_kernel` 占了 GPU kernel 时间的 96%。**
   - `self_attention_kernel` 单次 6.47 ms，是绝对热点。朴素实现：直接在 global memory 做 Q×K → softmax → ×V。
   - `linear_kernel` 单次 0.266 ms，调了 6,304 次（28 层 × 7 个 linear × 32 步 ≈ 6,272，吻合）。
     朴素 1D grid-stride loop。

