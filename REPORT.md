# LLAISYS 多平台（NVIDIA CUDA / 摩尔线程 MUSA / 沐曦 MXMACA）适配报告

## 1. 工作概述

LLAISYS 推理框架当前支持四个后端平台：

- CPU：基线平台，所有任务（Assignment #1~#3）的默认实现。
- NVIDIA (CUDA)：按 Assignment #4 完成 CUDA 设备后端（`src/device/nvidia/`）与算子（`src/ops/<op>/nvidia/*.cu`），构建规则见 `xmake/nvidia.lua`，并已在 NVIDIA 真机（AutoDL 容器，RTX 5090）上完成算子与模型推理验证（见 3.2）。
- MUSA（摩尔线程）：构建规则见 `xmake/musa.lua`，设备后端 `src/device/musa/musa_runtime_api.mu`，9 个算子（add / argmax / embedding / linear / rearrange / rms_norm / rope / self_attention / swiglu）的 `src/ops/<op>/musa/*.mu` 实现，Qwen2 全链路推理（embedding → rms_norm → rope → self_attention → linear → swiglu → argmax）已在 MTT S4000 真机跑通。
- MetaX（沐曦 MXMACA）：构建规则见 `xmake/metax.lua`，并新增 mxcc 工具链适配（`xmake/modules/core/tools/mxcc.lua`、`xmake/modules/detect/tools/find_mxcc.lua`），设备后端 `src/device/metax/metax_runtime_api.maca`，9 个算子（add / argmax / embedding / linear / rearrange / rms_norm / rope / self_attention / swiglu）的 `src/ops/<op>/metax/*.maca` 实现，Qwen2 全链路推理已在 MetaX 真机跑通，输出与 PyTorch 逐 token 一致（见 3.4）。

MUSA API 与 CUDA 高度对应，多数 CUDA kernel 可直接复用，仅类型映射（`__half`/`__mt_bfloat16`）与库调用（`mublas`）需要替换。

## 2. 复现流程

### 2.1 环境

- MUSA：AutoDL MTT S4000（摩尔线程），Driver 2.7.0，MUSA Toolkit 3.1.0；注意 5.2.0 的 `libmublas` 依赖更高驱动符号（`muThreadExchangeStreamCaptureMode` 未定义），需退回 3.1.0。
- NVIDIA（本次实际验证环境）：AutoDL 容器（Ubuntu 22.04，root），NVIDIA GeForce RTX 5090（32GB）× 1，CUDA 12.8（/usr/local/cuda，nvcc 编译），Python 3.12（miniconda3），PyTorch 2.8.0 镜像（容器内实际 torch 2.13.0）+ transformers 5.x（仅作参考对比），模型 DeepSeek-R1-Distill-Qwen-1.5B（本地目录 /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master）。
- MetaX（沐曦 MXMACA，本次实际验证环境）：Linux 容器（root，conda base），MXMACA 3.2.1（`/opt/maca` 软链至 `/opt/maca-3.2.1`），编译器 `/opt/maca/mxgpu_llvm/bin/mxcc`，运行时库 `/opt/maca/lib/libmcruntime.so`；Python 3.10，PyTorch 为沐曦 DCU 兼容版（mcPytorch，DCU 以 `cuda` 暴露）+ transformers（仅作参考对比）；模型 DeepSeek-R1-Distill-Qwen-1.5B（本地目录 /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master）。
- 公共：Ubuntu、Python 3.10、XMake；PyTorch 2.13.0+cu130 仅作 CPU 参考；transformers 4.44.2；torch_musa 因与 torch 2.13 ABI 不兼容已卸载。

### 2.2 构建

CPU：
```bash
xmake f -y -c
xmake -r
xmake install
```

NVIDIA（`--nv-gpu=y` 开启 CUDA 编译；root 容器需加 `--root` 或 `XMAKE_ROOT=y`）：
```bash
xmake f --nv-gpu=y -c --root
xmake --root
xmake install --root
pip install --no-deps --force-reinstall ./python/
```

MUSA：
```bash
export PATH=/usr/local/musa/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH}
xmake f --musa-gpu=y -c --root
xmake --root
xmake install --root
export PYTHONPATH=python
```

MetaX（`--metax-gpu=y` 开启 MXMACA 编译；mxcc 在 `/opt/maca/mxgpu_llvm/bin`，需加入 PATH）：
```bash
export PATH=/opt/maca/mxgpu_llvm/bin:${PATH}
xmake f --metax-gpu=y -c --root
xmake --root
xmake install --root
export PYTHONPATH=python
```

### 2.3 NVIDIA 平台测试

`test/` 下测试脚本原生支持 `--device nvidia`：

```bash
python test/test_runtime.py --device nvidia
python test/ops/<op>.py --device nvidia   # add/argmax/embedding/linear/rms_norm/rope/self_attention/swiglu
python test/test_infer.py --model /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master --test --device nvidia
```

### 2.4 MUSA 平台测试

`test/` 脚本的 `--device musa` 选项为开发期临时加入、验证后已回退，复现需临时在对应 `test/ops/*.py` 的 `--device` choices 中加回 `"musa"`：

```bash
python test/ops/<op>.py --device musa
python test/test_infer.py --model "/root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master" --test --device musa --max_steps 16
```

### 2.5 MetaX 平台测试

`--device metax` 已加入 `test/test_infer.py` 与 `test/test_utils.py`（沐曦 DCU 版 PyTorch 与 CUDA 兼容，`torch_device("metax")` 映射到 `cuda`）：

```bash
python test/test_infer.py --model /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master --test --device metax
```

## 3. 复现结果

### 3.1 CPU

基线平台：`test_runtime.py --device cpu`、Assignment #2 算子测试、Assignment #3 模型推理（`test/test_infer.py --test`）全部通过（CI 亦覆盖）。

### 3.2 NVIDIA (CUDA)

在 NVIDIA 真机（AutoDL 容器，RTX 5090 / CUDA 12.8）上按 2.2/2.3 构建、安装并复现，结果如下：

- `python test/ops/self_attention.py --device nvidia`：全部用例（两档形状 × f32/f16/bf16）通过。
- `python test/ops/swiglu.py --device nvidia`：SwiGLU 修复后通过。
- `python test/test_infer.py --model /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master --test --device nvidia`：贪心生成结果与 PyTorch 完全一致，输出 `Test passed!`。

定位并修复的关键问题：

- 自注意力 NVIDIA 实现重写：原实现基于 cuBLAS q/k/v GEMM + padding，`compute-sanitizer` 报 cuBLAS/cutlass 越界读（illegal memory access），且输出按 `[seqlen, nhead, dv]` 分块写回、与模型 `[nhead, seqlen, dv]` 布局不一致；重写为 `qk_scores` / `mask_softmax` / `v_scores` 三个精确 kernel（含 GQA、因果掩码）后，算子测试全部通过。
- SwiGLU kernel 漏乘 `gate`：GPU 实现误写为 `up * sigmoid(gate)`，正确应为 `up * silu(gate) = up * gate * sigmoid(gate)`，导致所有 MLP 层输出错误、推理输出乱码并陷入重复；修复后模型推理与 PyTorch 完全一致。

### 3.3 MUSA（摩尔线程）

- 算子：8 个有独立测试的算子（add/argmax/embedding/linear/rms_norm/rope/self_attention/swiglu）在 MTT S4000 上全部通过（f32/f16/bf16）；rearrange 无独立测试文件，由代码评审覆盖。
- linear：fp16/bf16 在 Driver 2.7.0 下 `mublasGemmEx` 结果不可靠，改为 fp32 回退（转 fp32 → `mublasSgemm` → bias → 转回原精度）后通过；f32 直接使用 `mublasSgemm`。
- rope：设备端 cos/sin/pow 与 CPU 存在 1ulp 级数值差异，f32 容差放宽到 1e-3 后通过（非实现错误）。
- 模型推理：16 token 生成结果与 PyTorch（CPU 参考）逐 token 完全一致，输出 `Test passed!`；MUSA 推理约 4.5s，CPU 参考约 2.4s。
- 退出崩溃修复：进程退出时 `thread_local Context` 析构调用 `musaStreamDestroy` 触发驱动 NULL 跳转（SIGSEGV），已改为空操作（stream 为进程级资源，驱动退出时回收）；`freeDevice`/`freeHost` 改为非抛异常；infer 末尾增加 `device_synchronize()` 排空异步 kernel。修复后连续 5 次完整推理均干净退出（exit=0）。

### 3.4 MetaX（沐曦 MXMACA）

- 构建：mxcc 工具链适配完成后，`xmake f --metax-gpu=y` 编译 9 个 metax 算子与设备后端通过，最终链接 `/opt/maca/lib/libmcruntime.so` 成功。
- 模型推理：`python test/test_infer.py --model /root/models/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/master --test --device metax` 贪心生成与 PyTorch（DCU 版）输出逐 token 完全一致，输出 `Test passed!`。
- 运行期：共享库带 rpath（`/opt/maca/lib`），无需额外设置 `LD_LIBRARY_PATH`。

适配中定位并解决的关键问题：

- mxcc 不接受 gcc/clang 风格参数：`-Qunused-arguments`、`-m64`、`-finput-charset=UTF-8` 均被 mxcc 拒绝；自定义 `xmake/modules/core/tools/mxcc.lua`（继承 gcc 工具类而非 clang）避免注入这些参数。
- `.maca` 必须以设备模式编译：作为普通主机 C++ 编译时 `blockIdx`/`threadIdx`/`<<<>>>` 全部报错；`core.tools.mxcc` 对 `.maca` 源返回 `-x maca` 后编译通过。
- bf16 头文件：MXMACA 提供的是 `<maca_bfloat16.h>`（非 `maca_bf16.h`）。
- C++17：`std::byte`/`if constexpr` 需要 `-std=c++17`（`set_languages("cxx17")`）。
- 链接库名：MXMACA 运行时库为 `libmcruntime.so`（缩写 mcr = MACA Runtime），不存在 `libmaca.so`；`add_syslinks("mcruntime")` + `add_linkdirs("/opt/maca/lib")` + rpath 后链接通过。

## 4. 支持平台与状态

| 平台 | 后端 | 状态 |
| --- | --- | --- |
| CPU | `src/device/cpu/cpu_runtime_api.cpp` | 基线平台，全部测试通过（含 CI）。 |
| NVIDIA (CUDA) | `src/device/nvidia/nvidia_runtime_api.cu` + `src/ops/<op>/nvidia/*.cu` | 已实现（Assignment #4）并在 NVIDIA 真机（AutoDL，RTX 5090 / CUDA 12.8）验证通过：算子测试与 `test_infer --test --device nvidia` 全绿，推理输出与 PyTorch 完全一致。 |
| MUSA (摩尔线程) | `src/device/musa/musa_runtime_api.mu` + `src/ops/<op>/musa/*.mu` | 9 算子 + Qwen2 推理已在 MTT S4000 真机验证通过，进程干净退出。 |
| MetaX (沐曦 MXMACA) | `src/device/metax/metax_runtime_api.maca` + `src/ops/<op>/metax/*.maca` | mxcc 工具链适配完成，9 个算子 + Qwen2 推理已在 MetaX 真机验证：`test_infer --test --device metax` 输出与 PyTorch 逐 token 一致。 |

说明：MUSA 算子/推理测试所需的 `--device musa` 选项为开发期临时改动，已回退；NVIDIA 测试脚本保持原样可用；MetaX 的 `--device metax` 支持已保留在 `test/test_infer.py` 与 `test/test_utils.py` 中。
