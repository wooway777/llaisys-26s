# 作业 #4：天数智芯（Iluvatar CoreX）适配实现笔记

## 1. 概览

作业 #4 要求从 Nvidia / 天数 / 摩尔 / 沐曦中选至少两款 CUDA 类平台。本笔记覆盖**天数智芯（Iluvatar CoreX）**后端的接入（Runtime API + 9 个算子 + 模型零改动），与已完成的 [NVIDIA 后端](assignment4_nvidia.md) 平行。

天数智芯的软件栈（IXUCA / CoreX SDK）在设计上高度兼容 CUDA：它提供 **`iXcc`** 编译器（drop-in 替代 `nvcc`，基于 Clang，能原生识别 `.cu` 文件里的 `__global__` / `<<<>>>` / `cuda*` 调用）以及 **`libixcudart`** 运行时（drop-in 替代 `libcudart`）。因此 NVIDIA 后端那套代码几乎可以**原样复用**，只需要：

1. 换一个命名空间（`nvidia` → `iluvatar`）与设备枚举值；
2. 换一个编译开关（`ENABLE_NVIDIA_API` → `ENABLE_ILUVATAR_API`）；
3. 换一套 xmake 编译配置（编译器路径、运行时库名、链接/头文件目录）。

三层任务全部完成：

| 层 | 内容 | 状态 |
|----|------|------|
| Runtime API | `src/device/iluvatar/` 的 12 个函数 | ✅ |
| 算子 | `src/ops/*/iluvatar/` 的 9 个 naive 内核 | ✅ |
| 模型 | `src/models/qwen2/` **零改动**（设备无关设计复用） | ✅ |

> 关键约束沿用作业 #3：`test_infer.py --test` 用 `assert llaisys_tokens == tokens` 做逐 token 完全相等断言，而 token 由 `argmax(logits)` 决定。所以 GPU 算子的数值必须与 CPU 参考对齐到 **argmax 结果相同** 的程度。本实现与 NVIDIA 后端一致，追求**逐位（bit-exact）一致**，见 [第 4 节](#4-位级对齐corex_commoncuh)。

## 2. 设备枚举与宏开关

[include/llaisys.h](../include/llaisys.h) 的 `llaisysDeviceType_t` 新增：

```c
typedef enum {
    LLAISYS_DEVICE_CPU = 0,
    LLAISYS_DEVICE_NVIDIA = 1,
    LLAISYS_DEVICE_ILUVATAR = 2,
    LLAISYS_DEVICE_TYPE_COUNT
} llaisysDeviceType_t;
```

`ENABLE_ILUVATAR_API` 宏贯穿代码库，与 `ENABLE_NVIDIA_API` 完全对称：

- [src/device/runtime_api.hpp](../src/device/runtime_api.hpp) 里 `iluvatar::getRuntimeAPI()` 被 `#ifdef ENABLE_ILUVATAR_API` 包住；
- [src/device/runtime_api.cpp](../src/device/runtime_api.cpp) 里 `case LLAISYS_DEVICE_ILUVATAR` 在宏关闭时返回 `getUnsupportedRuntimeAPI()`（`get_device_count()` 返回 0，`Context` 便不会为它创建 runtime）——这保证**纯 CPU / 纯 NVIDIA 构建完全不受影响**；
- 每个算子的 `op.cpp` 里 `#include "iluvatar/*.hpp"` 和 `case LLAISYS_DEVICE_ILUVATAR` 分支同样被宏包住。

> 注意：`context.cpp` 的 `Context` 构造函数会遍历 `1 .. LLAISYS_DEVICE_TYPE_COUNT` 并调用 `llaisysGetRuntimeAPI`，所以**枚举里新增设备类型必须同步在 `getRuntimeAPI` 里补 case**（宏关闭时返回 unsupported），否则会 throw 把 CPU 构建搞挂。

## 3. 构建集成：`--ilu-gpu` 开关与 `iluvatar.lua`

[xmake.lua](../xmake.lua) 新增与 `nv-gpu` 平行的菜单选项：

```lua
option("ilu-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for Iluvatar CoreX GPU")
option_end()

if has_config("ilu-gpu") then
    add_defines("ENABLE_ILUVATAR_API")
    includes("xmake/iluvatar.lua")
end
```

并给 `llaisys-device` / `llaisys-ops` 目标条件性地 `add_deps` 上 `llaisys-device-iluvatar` / `llaisys-ops-iluvatar`，最终 `llaisys` 共享库在 `has_config("ilu-gpu")` 时补上 `add_syslinks("ixcudart")` + 链接/运行时目录（`$COREX_HOME/lib`，缺省 `/usr/local/corex/lib`）。

[xmake/iluvatar.lua](../xmake/iluvatar.lua) 与 [nvidia.lua](../xmake/nvidia.lua) 逐条对应，仅三点不同：

| 项 | nvidia.lua | iluvatar.lua |
|----|-----------|--------------|
| 运行时库 | `cudart` | `ixcudart` |
| 头文件目录 | （xmake 自动） | `$COREX_HOME/include` |
| 目标架构 | `-gencode arch=compute_120,code=sm_120` | 交给 `iXcc` 默认探测 |

保留的关键 flag（与 NVIDIA 同理）：

1. **`set_values("cuda.rdc", false)`**：每个 `.cu` 自包含，绕开 device-link 对最终共享库被静默跳过的问题。
2. **`--fmad=false`**：CPU 基准用 `gcc -O3`（x86-64 无 FMA），设备侧也须关闭 FMA 收缩才能逐位一致。`iXcc` 基于 Clang，若它不认 `--fmad=false`，可替换成 `-Xcompiler -ffp-contract=off`（见 iluvatar.lua 顶部注释）。
3. **`-Xcompiler -fPIC / -fvisibility=hidden / -Wno-unknown-pragmas`**：常规。

## 4. 位级对齐（`corex_common.cuh`）

[src/ops/iluvatar/iluvatar_common.cuh](../src/ops/iluvatar/iluvatar_common.cuh) 与 [nvidia_common.cuh](../src/ops/nvidia/nvidia_common.cuh) 逻辑逐字一致，只换命名空间为 `llaisys::ops::iluvatar`。核心思想不变：

> **算术全程 float32，只在元素边界做 bf16/fp16 转换；转换与 CPU 的 `types.hpp` 逐位复刻；不碰 `__half`/`__nv_bfloat16` 的算术路径。**

- `bf16_to_f32_device` / `f32_to_bf16_device`：bf16↔fp32 位操作，RNE 舍入；
- `f16_to_f32_device` / `f32_to_f16_device`：手写 IEEE 转换，fp16 用**截断**（与 CPU 一致）；
- `expf_host`：`(float)exp((double)x)` 精确复现 glibc `expf`（correctly rounded）；
- `cosf`/`sinf` **不能在设备算**（glibc 非 correctly rounded），rope 在 host 预计算三角表再上传；
- `sqrtf` 与 fp32 除法 IEEE correctly rounded，天然逐位一致。

## 5. 算子分发层

所有 9 个算子的 `op.cpp` 都改成与 NVIDIA 一样的模式：前置校验 → `setDevice` → `switch(deviceType())` 多一个 `#ifdef ENABLE_ILUVATAR_API case LLAISYS_DEVICE_ILUVATAR` 分支。校验在分发之前，CPU 与 Iluvatar 共享同一套前置检查。

9 个内核全部是 naive 版（一元素/一行一线程、float32 顺序累加），与 NVIDIA 后端逐位对齐；每个 launcher 结尾统一 `cudaGetLastError()` + `cudaStreamSynchronize(0)`。

| 算子 | 文件 | 要点 |
|------|------|------|
| add | [add_iluvatar.cu](../src/ops/add/iluvatar/add_iluvatar.cu) | 逐元素 `from_f32(to_f32(a)+to_f32(b))` |
| argmax | [argmax_iluvatar.cu](../src/ops/argmax/iluvatar/argmax_iluvatar.cu) | 一线程扫一行，比较在 float32 里做 |
| embedding | [embedding_iluvatar.cu](../src/ops/embedding/iluvatar/embedding_iluvatar.cu) | 纯字节拷贝，四种索引类型 |
| linear | [linear_iluvatar.cu](../src/ops/linear/iluvatar/linear_iluvatar.cu) | 一输出元素一线程，K 维顺序累加 |
| rms_norm | [rms_norm_iluvatar.cu](../src/ops/rms_norm/iluvatar/rms_norm_iluvatar.cu) | 一行一线程，`1/sqrtf(mean_sq+eps)` |
| rope | [rope_iluvatar.cu](../src/ops/rope/iluvatar/rope_iluvatar.cu) | host 端预计算 cos/sin 表再上传 |
| rearrange | [rearrange_iluvatar.cu](../src/ops/rearrange/iluvatar/rearrange_iluvatar.cu) | host 元数据（shape/strides）上传 device |
| self_attention | [self_attention_iluvatar.cu](../src/ops/self_attention/iluvatar/self_attention_iluvatar.cu) | 一 (query,head) 一线程，scratch 由 launcher 分配 |
| swiglu | [swiglu_iluvatar.cu](../src/ops/swiglu/iluvatar/swiglu_iluvatar.cu) | `u * g/(1+expf_host(-g))` |

## 6. Runtime API

[src/device/iluvatar/iluvatar_runtime_api.cu](../src/device/iluvatar/iluvatar_runtime_api.cu) 把 12 个 `LlaisysRuntimeAPI` 函数一一映射到 CoreX 的 `cuda*` 运行时（与 NVIDIA 版逐字一致，只把 `CHECK_CUDA` 换成 `CHECK_ILUVATAR`）。错误检查宏在 [iluvatar_check.hpp](../src/device/iluvatar/iluvatar_check.hpp)，因为 `libixcudart` 复用 `cudaError_t`/`cudaGetErrorString` 接口，所以宏体不变。memcpy kind 四态映射、`size==0`/`nullptr` 防御式早退与 NVIDIA 版相同。

## 7. 模型代码零改动

与 NVIDIA 后端一样，`src/models/qwen2/` 一行没改。作业 #3 埋的伏笔再次兑现：

- `copyIntoCache` 的 `_device == CPU ? H2H : D2D`；
- C API 里 `memcpy_sync(D2H)` 拷回 argmax 索引；
- Python 前端按设备选 `H2H/D2H`。

新增 Iluvatar 后端后，模型层、采样层、Python 前端原样复用。

## 8. Python 前端与测试

- [llaisys_types.py](../python/llaisys/libllaisys/llaisys_types.py)：`DeviceType` 新增 `ILUVATAR = 2`（`COUNT` 改为 3）。
- [test_utils.py](../test/test_utils.py)：`torch_device` / `llaisys_device` / `device_name` 三处映射新增 `"iluvatar"`。Iluvatar 的 PyTorch 是 CUDA 兼容版，张量仍在 `cuda:` 命名空间下。
- 各 `test/ops/*.py`、`test/test_runtime.py`、`test/test_infer.py` 的 `--device` choices 都加入 `"iluvatar"`。

## 9. 构建与测试（在天数智芯机器上）

```bash
# 1) 准备 SDK 环境（示例，具体以平台实际路径为准）
export COREX_HOME=/usr/local/corex
export PATH=$COREX_HOME/bin:$PATH
export LD_LIBRARY_PATH=$COREX_HOME/lib:$LD_LIBRARY_PATH

# 2) 打开 Iluvatar 支持并重编译
#    --cu 指向 iXcc（nvcc 兼容编译器）；若 SDK 提供 nvcc 符号链接，
#    也可用 xmake f --ilu-gpu=y --cuda=$COREX_HOME
xmake f --ilu-gpu=y --cu=$COREX_HOME/bin/iXcc -cv
xmake
xmake install        # 拷贝 .so 到 python/llaisys/libllaisys/

# 3) Runtime API 测试
python test/test_runtime.py --device iluvatar

# 4) 算子测试（每个算子一个脚本）
python test/ops/add.py --device iluvatar
python test/ops/argmax.py --device iluvatar
python test/ops/embedding.py --device iluvatar
python test/ops/linear.py --device iluvatar
python test/ops/rms_norm.py --device iluvatar
python test/ops/rope.py --device iluvatar
python test/ops/self_attention.py --device iluvatar
python test/ops/swiglu.py --device iluvatar

# 5) 端到端推理（argmax，逐 token 对齐断言）
python test/test_infer.py --model <模型目录> --test --device iluvatar
```

## 10. 平台状态

| 平台 | 状态 | 说明 |
|------|------|------|
| CPU | ✅ 完整支持 | 作业 #1–#3 已实现，本次回归未受影响 |
| NVIDIA | ✅ 完整支持 | 作业 #4 已实现（runtime + 9 算子 + 模型零改动） |
| Iluvatar CoreX（天数智芯） | ✅ 代码就绪 | runtime + 9 算子 + 模型零改动；需在天数智芯算力上编译验证 |

## 11. 心得与踩坑

1. **nvcc 兼容是最大红利**：天数智芯的 `iXcc`/`libixcudart` 是 nvcc/cudart 的 drop-in 替代，NVIDIA 后端那套内核代码几乎零改动复用，只换命名空间、宏和编译配置。写第一套后端时就把"平台相关 vs 平台无关"分清楚，第二套平台的成本是 O(机械替换) 而不是 O(重写)。

2. **设备枚举新增必须同步 `getRuntimeAPI` 的 case**：`Context` 会遍历所有设备类型，case 缺失（宏关闭时）会走 `default: EXCEPTION_UNSUPPORTED_DEVICE` 直接 throw，把原本好好的 CPU 构建搞挂。宏关闭时返回 unsupported runtime（device_count=0）是正确姿势。

3. **逐位一致靠"同样的算术 + 同样的舍入"**：`--fmad=false` 关 FMA 收缩、`from_f32` 的舍入模式（bf16 RNE / fp16 截断）与 CPU `types.hpp` 一字不差、超越函数逐个判定能否跨设备对齐。这些约束是设备无关的，换到 iXcc 上依然成立。

4. **架构差异要留意 warp size**：天垓系列 warp size 是 64（CUDA 是 32）。本作业的 naive 内核没有用到 `__syncwarp` / `__shfl` / `warpSize` 等 warp 级原语，所以不受影响；但若后续引入 warp 级优化（如 softmax 的 warp reduce），必须显式处理这个差异。

5. **环境相关的构建参数要集中且可配置**：`COREX_HOME` 路径、编译器二进制名、目标架构这些在不同机器/不同 SDK 版本可能不同。把它们集中到 `iluvatar.lua` 顶部（用 `os.getenv("COREX_HOME")` 带缺省），并在文档里写清 `--cu=` 的指定方式，比散落在代码里更容易被复现。
