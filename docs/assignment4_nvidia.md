# 作业 #4：NVIDIA CUDA 集成实现笔记

## 1. 作业概览

本作业要把 LLAISYS 从"纯 CPU"扩展成"同构异构"框架——接入 **NVIDIA GPU（CUDA）**，让作业 #2 的算子、作业 #3 的 Qwen2 推理能在 GPU 上跑，并且结果要与 CPU 参考、进而与 PyTorch **逐 token 完全一致**。

作业 #4 的三层任务（见 [README.md](../README.md) 的 Assignment #4）：

1. **实现 CUDA Runtime API**：把 `src/device/cpu/cpu_runtime_api.cpp` 那套 12 个函数（设备管理 / 流 / 内存 / 拷贝）用 CUDA Runtime API 重新实现一遍。
2. **实现 CUDA 算子**：在每个算子目录下新建 `nvidia/` 子目录写 CUDA 内核，用 `--nv-gpu=y` 打开 CUDA 支持，跑 `python test/ops/*.py --device nvidia`。
3. **让模型跑在 GPU 上**：`python test/test_infer.py --model <dir> --test --device nvidia`，输出与 PyTorch 逐 token 相等。

关键约束（沿用作业 #3 的教训）：`test_infer.py --test` 用 `assert llaisys_tokens == tokens` 做**逐 token 完全相等**断言，而 token 由 `argmax(logits)` 决定。这意味着 GPU 算子的数值必须与 CPU 参考对齐到 **"argmax 结果相同"** 的程度——实际上本作业更狠，做到了**逐位（bit-exact）一致**，详见 [第 4 节](#4-核心位级对齐nvidia_commoncuh)。

> 说明：作业要求"从 Nvidia / Iluvatar / Metax / Moore Threads 中选两套 CUDA 类平台"。本笔记只覆盖当前 changeset 里已完成的 **NVIDIA** 后端（runtime + 9 个算子 + 模型零改动）。另一套平台的接入不在本笔记范围内。

## 2. 构建集成：`--nv-gpu` 开关与 `nvidia.lua`

### 2.1 开关：`option("nv-gpu")` + `ENABLE_NVIDIA_API` 宏

[xmake.lua:11-20](../xmake.lua#L11-L20) 定义了一个菜单选项，作为编译开关：

```lua
option("nv-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for Nvidia GPU")
option_end()

if has_config("nv-gpu") then
    add_defines("ENABLE_NVIDIA_API")
    includes("xmake/nvidia.lua")
end
```

`ENABLE_NVIDIA_API` 这个宏贯穿整个代码库：`src/device/runtime_api.hpp` 里 `nvidia::getRuntimeAPI()` 被它包住，每个算子的 `op.cpp` 里 `#include "nvidia/*.hpp"` 和 `case LLAISYS_DEVICE_NVIDIA` 分支也被它包住。开关关闭时，CUDA 代码一行都不编译，纯 CPU 构建不受影响。

### 2.2 两个新的静态库目标（[xmake/nvidia.lua](../xmake/nvidia.lua)）

新增两个与 CPU 侧平行的静态库：

| 目标 | 职责 | 源文件 |
|------|------|--------|
| `llaisys-device-nvidia` | CUDA Runtime API + 每设备资源 | `src/device/nvidia/*.cu` |
| `llaisys-ops-nvidia` | 9 个算子的 naive CUDA 内核 | `src/ops/*/nvidia/*.cu` |

它们分别被 [xmake.lua:41-43](../xmake.lua#L41-L43) 的 `llaisys-device` 和 [xmake.lua:90-92](../xmake.lua#L90-L92) 的 `llaisys-ops` 条件性地 `add_deps`，最终 `llaisys` 共享库在 `has_config("nv-gpu")` 时补上 `add_syslinks("cudart")` + rpath（[xmake.lua:135-139](../xmake.lua#L135-L139)）。依赖链变成 `llaisys → llaisys-models → llaisys-ops → llaisys-ops-nvidia` 和 `llaisys → llaisys-device → llaisys-device-nvidia`。

### 2.3 三个关键编译 flag ⭐

`nvidia.lua` 里三个 flag 每个都是踩坑换来的：

1. **`set_values("cuda.rdc", false)`**：xmake 默认给 nvcc 加 `-rdc=true`（relocatable device code），编译后会做一步 `nvlink` device-link。但最终的 `llaisys` 共享库是 gcc 编译的、**自身没有 .cu 文件**，这个 device-link 步骤会被**静默跳过**，导致内核等 device 符号未定义。`rdc=false` 让每个 `.cu` 自包含（kernel + launcher 同一个编译单元，无跨 TU 的 device 调用），就绕开了 device-link 的依赖。

2. **`--fmad=false`**：CPU 基准是用 `gcc -O3`（无 `-march`、无 FMA 收缩）编译的。nvcc 默认会把 `mul + add` 收缩成一条 FMA 指令，而 FMA 只在最后舍入一次，结果与"两次 IEEE 舍入"在末位可能不同。关掉 FMA 收缩，GPU 的 `a*b + c` 才与 CPU 逐位一致。

3. **`-gencode arch=compute_120,code=sm_120`**：显式指定本机 GPU（RTX 5070 Ti，CUDA 13.3）的架构，避免 nvcc 自动探测出问题。

其余是常规 flag：`-Xcompiler -fPIC`、`-Xcompiler -fvisibility=hidden`、`-Xcompiler -Wno-unknown-pragmas`，以及 `add_syslinks("cudart")`。

## 3. CUDA Runtime API 实现

### 3.1 12 个函数一一映射到 CUDA Runtime

接口由 [include/llaisys/runtime.h](../include/llaisys/runtime.h) 的 `LlaisysRuntimeAPI` 结构体定义（12 个函数指针），[src/device/nvidia/nvidia_runtime_api.cu](../src/device/nvidia/nvidia_runtime_api.cu) 全部实现，原先是 `TO_BE_IMPLEMENTED()` 桩：

| LLAISYS API | CUDA 实现 | 说明 |
|-------------|-----------|------|
| `getDeviceCount` | `cudaGetDeviceCount` | 返回可用 GPU 数 |
| `setDevice` | `cudaSetDevice` | 切换当前设备 |
| `deviceSynchronize` | `cudaDeviceSynchronize` | 全设备同步 |
| `createStream` | `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)` | 非阻塞流 |
| `destroyStream` | `cudaStreamDestroy` | 空指针防御 |
| `streamSynchronize` | `cudaStreamSynchronize` | 流同步 |
| `mallocDevice` / `freeDevice` | `cudaMalloc` / `cudaFree` | 设备内存 |
| `mallocHost` / `freeHost` | `cudaMallocHost` / `cudaFreeHost` | 页锁定主机内存 |
| `memcpySync` | `cudaMemcpy` | 同步拷贝 |
| `memcpyAsync` | `cudaMemcpyAsync` | 异步拷贝（带流） |

两个值得注意的细节：

1. **memcpy kind 映射**（[nvidia_runtime_api.cu:72-85](../src/device/nvidia/nvidia_runtime_api.cu#L72-L85)）：把 LLAISYS 的 `LLaisysMemcpyKind` 四态（`H2H/H2D/D2H/D2D`）映射到 `cudaMemcpyHostToHost/HostToDevice/DeviceToHost/DeviceToDevice`，非法值 throw。
2. **防御式早退**：`memcpySync`/`memcpyAsync` 对 `size == 0` 直接 return，`freeDevice`/`freeHost`/`destroyStream` 对 `nullptr` 直接 return——避免把空指针/零长度喂给 CUDA。

### 3.2 统一错误处理：`CHECK_CUDA` 宏

[src/device/nvidia/cuda_check.hpp](../src/device/nvidia/cuda_check.hpp) 提供 `CHECK_CUDA(call)`：每次 CUDA Runtime 调用都检查返回码，失败时打印 `[CUDA ERROR] <错误信息> at <file>:<line> in <func>` 并 `throw std::runtime_error`。整个 nvidia 后端（runtime + 所有算子 launcher）都用它，出错时能立刻定位到具体文件和行。

### 3.3 每设备资源 `Resource`

[src/device/nvidia/nvidia_resource.cuh](../src/device/nvidia/nvidia_resource.cuh) 定义 `nvidia::Resource`，继承 `DeviceResource` 并传 `LLAISYS_DEVICE_NVIDIA` + `device_id`。本作业没有在资源里存额外状态（作业提示可以在 [nvidia_resource.cu](../src/device/nvidia/nvidia_resource.cu) 里存 cuBLAS handle 之类的资源，但 naive 内核用不上），所以析构直接 `= default`。

## 4. 核心：位级对齐（`nvidia_common.cuh`）⭐

这是本作业最难的、也是最有价值的部分。**目标不是"算对"，而是"算得和 CPU 参考逐位一样"**——因为 token 相等断言把压力全部传导到了数值精度上。

[src/ops/nvidia/nvidia_common.cuh](../src/ops/nvidia/nvidia_common.cuh) 是所有 CUDA 内核共享的设备端辅助头，核心思想一句话：

> **算术全程用 float32，只在元素边界做 bf16/fp16 转换，并且转换和 CPU 的 `types.hpp` 逐位复刻；不碰 `__half`/`__nv_bfloat16` 的算术路径。**

### 4.1 类型转换的位级复刻

把 [src/utils/types.hpp](../src/utils/types.hpp) 里的转换函数逐位移植成 device 版本：

| 函数 | 与 CPU 的对应 | 要点 |
|------|--------------|------|
| `bf16_to_f32_device` | `bf16_to_f32` | `u16 << 16` 当 fp32 位模式 |
| `f32_to_bf16_device` | `f32_to_bf16` | **round-to-nearest-even**：`(bits + 0x7FFF + ((bits>>16)&1)) >> 16` |
| `f16_to_f32_device` | `f16_to_f32` | 完整处理非规格化数/无穷/NaN 的手写 IEEE 转换 |
| `f32_to_f16_device` | `f32_to_f16` | **截断**（不是 RNE，与 CPU 一致） |

配合 `to_f32<T>` / `from_f32<T>` 两个模板分发器，每个 kernel 都是 `from_f32<T>(to_f32(x) op to_f32(y))` 的形态，与 CPU 的 `utils::cast<T>(utils::cast<float>(x) + ...)` 一一对应。

> 关键：**不用 `__half`/`__nv_bfloat16` 做算术**。CUDA 内置半精度类型有自己的舍入/累加行为，与 CPU 的"先转 float32 再算再转回"不一致。这里所有元素在进出 kernel 时都是裸 `uint16_t`（`bf16_t`/`fp16_t` 就是包了 `uint16_t` 的结构体），算术在 float32 里做。

### 4.2 超越函数的坑：expf 能用 double 包，cosf/sinf 不能 ⭐

CPU 参考（[self_attention_cpu.cpp](../src/ops/self_attention/cpu/self_attention_cpu.cpp) 用 `std::exp`，[rope_cpu.cpp](../src/ops/rope/cpu/rope_cpu.cpp) 用 `cosf`/`sinf`/`powf`）依赖 glibc 的数学函数，而 GPU 的对应函数实现不同。逐位对齐需要逐个判断：

- **`expf`：可以用 `(float)exp((double)x)` 包**。glibc 的 `expf` 是 correctly rounded（结果 = 精确值的最近 float），所以"用 double 精度算 `exp(x)` 再 round 到 float"能精确复现它（实测 3M 样本 0 误差）。这就是 `expf_host`（[nvidia_common.cuh:95](../src/ops/nvidia/nvidia_common.cuh#L95)）。
- **`cosf`/`sinf`：不能用 double 包**。glibc 的 `cosf`/`sinf` **不是** correctly rounded，`(float)cos((double)x)` 在约 1% 的输入上差 1 ulp。所以 rope **不能在设备上算三角**，必须在 host 用 glibc 预计算 cos/sin 表再上传（见 [第 6.6 节](#66-ropehost-端预计算三角函数表)）。
- **`sqrtf` 和 float32 除法：IEEE correctly rounded**，CPU/GPU 都正确舍入，天然逐位一致，无需 wrapper。rms_norm 的 `1.f/sqrtf(mean_sq+eps)` 直接用即可。

这套"逐函数判定能不能跨设备对齐、不能就搬回 host 或换位运算"的方法论，是 GPU 算子与 CPU 参考逐位对齐的关键。

## 5. 算子分发层：每个 `op.cpp` 加一个分支

所有算子 `op.cpp` 都改成同一套模式——先校验，再按 `deviceType()` 分发：

```cpp
// 以 linear 为例（src/ops/linear/op.cpp）
#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif

void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    // ... 形状 / dtype / 连续性校验（与 CPU 共享，不分设备）...

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(...);                 // CPU 快路径
    }
    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());  // 切设备
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(...);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(...);              // GPU 内核
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
```

要点：

1. **形状/dtype/连续性校验在分发之前**，CPU 和 GPU 共享同一套前置检查，GPU 内核可以假设输入干净。
2. **分发前 `setDevice`**：确保当前线程的 CUDA context 切到目标设备（否则在错误的设备上 malloc/kernel launch）。
3. **NVIDIA 分支全部包在 `#ifdef ENABLE_NVIDIA_API` 里**，开关关闭时这些代码不编译，`#include` 也不发生。
4. 每个算子头文件（如 [linear_nvidia.hpp](../src/ops/linear/nvidia/linear_nvidia.hpp)）只暴露一个裸指针函数，签名与 CPU 版一致，只是拿的是设备指针。

## 6. 九个算子的 CUDA 内核

所有内核都是 **naive** 版本——一个线程处理一个输出元素（或一行），故意不调 cuBLAS/cuDNN。原因是本作业的**目标是位级一致而非速度**：cuBLAS 的浮点累加顺序、tile 划分、以及 bf16/fp16 的快速路径都与 CPU 参考不同，会对不齐。每个 launcher 结尾统一 `cudaGetLastError()` + `cudaStreamSynchronize(0)`（同步执行模型，与当前框架一致）。

### 6.1 `add` / `swiglu`：逐元素

[add_nvidia.cu](../src/ops/add/nvidia/add_nvidia.cu) 是 `c[i] = from_f32(to_f32(a[i]) + to_f32(b[i]))`，一个线程一个元素。`swiglu`（[swiglu_nvidia.cu](../src/ops/swiglu/nvidia/swiglu_nvidia.cu)）是 `silu = g / (1 + expf_host(-g))`，`out = u * silu`——注意 **exp 走 `expf_host` 的 double 包装**，与 CPU 的 `std::exp` 逐位一致。

### 6.2 `linear`：一个线程一个输出元素

[linear_nvidia.cu](../src/ops/linear/nvidia/linear_nvidia.cu) 一个线程算一个 `(m, n)` 输出，`K` 维在 float32 里**顺序累加**：

```cpp
size_t m = idx / N, n = idx % N;
const T *x = in + m * K, *w = weight + n * K;
float acc = 0.f;
for (size_t k = 0; k < K; k++) acc += to_f32(x[k]) * to_f32(w[k]);  // 顺序累加，与 CPU 一致
if (bias) acc += to_f32(bias[n]);
out[idx] = from_f32<T>(acc);
```

顺序累加 + `--fmad=false` 保证与 CPU 的 `for k` 循环逐位一致。bias 可空（`nullptr` 跳过），沿用作业 #3 的可空 bias 设计。

### 6.3 `rms_norm`：一个线程一行

[rms_norm_nvidia.cu](../src/ops/rms_norm/nvidia/rms_norm_nvidia.cu) 一个线程处理一行：先顺序累加 `sum_sq += v*v`（float32），再 `inv = 1.f / sqrtf(mean_sq + eps)`，最后逐元素 `y = v * inv * w`。`sqrtf` 和 fp32 除法 IEEE correctly rounded，无需 double 包装。

### 6.4 `argmax`：一个线程一行

[argmax_nvidia.cu](../src/ops/argmax/nvidia/argmax_nvidia.cu) 一个线程扫一行找最大值，写回 int64 的 `max_idx[i]` 和对应 dtype 的 `max_val[i]`。比较在 float32 里做（`to_f32` 后再比），`max_val` 直接拷贝原始行元素（不重新转换），与 CPU 一致。

### 6.5 `embedding`：纯字节拷贝 + 四种索引类型

[embedding_nvidia.cu](../src/ops/embedding/nvidia/embedding_nvidia.cu) 一个线程处理一个 `(i, c)` 输出元素：`out[i,c] = weight[idx[i], c]`。索引支持 `i32/i64/u32/u64`（`read_index` 设备函数分派），越界索引**静默跳过**——因为 kernel 里不能 throw，而 CPU 分发层已经在 host 校验过边界。

### 6.6 `rope`：host 端预计算三角函数表 ⭐

[rope_nvidia.cu](../src/ops/rope/nvidia/rope_nvidia.cu) 是本作业位级对齐最典型的例子。因为设备上 `cosf`/`sinf` 与 glibc 对不齐（见 [第 4.2 节](#42-超越函数的坑expf-能用-double-包cosfsinf-不能)），所以**整个 cos/sin 表在 host 算好再上传**：

```cpp
// host：先 D2H 把 pos_ids 拷回主机
CHECK_CUDA(cudaMemcpy(pos.data(), pos_ids, seqlen * sizeof(int64_t), cudaMemcpyDeviceToHost));
// host：den[j] = theta^(2j/d)，用 glibc powf —— 与 CPU rope 逐位一致
for (j) den[j] = powf(theta, (2.0f*j)/d);
// host：phi = pos/den，cosf/sinf —— 与 CPU rope 逐位一致
for (s) for (j) { phi = p / den[j]; cos_tab[s*half+j] = cosf(phi); sin_tab[...] = sinf(phi); }
// 上传 cos/sin 表，kernel 只查表做旋转
```

kernel 本身只是查表：`ap = a*c - b*sn; bp = b*c + a*sn`。一个线程处理一个 `(seq, head, half)` 元素。

### 6.7 `rearrange`：反解坐标 + 字节拷贝

[rearrange_nvidia.cu](../src/ops/rearrange/nvidia/rearrange_nvidia.cu) 一个线程处理一个输出元素：从 flat 输出索引反解 mixed-radix 坐标，乘 `strides` 得到源偏移，逐字节拷贝。因为 `shape`/`strides` 是 host 指针（来自分发层的张量元数据），launcher 先 `cudaMalloc` + `cudaMemcpy` 把它们上传到 device，用完 `cudaFree`。这是唯一需要把 host 元数据搬到 device 的算子（其他算子的形状都硬编码在 kernel 参数里）。

### 6.8 `self_attention`：一个线程一个 (query, head)，scratch 由 launcher 分配

[self_attention_nvidia.cu](../src/ops/self_attention/nvidia/self_attention_nvidia.cu) 是逻辑最重的 kernel，一个线程算一个 `(i, h)` 的注意力输出，三步与 CPU 完全镜像：

1. **算 scaled scores**：`last = i + (kvlen - qlen)` 是因果上界，`j > last` 就 break；`dot` 在 float32 顺序累加，`dot *= scale`。
2. **数值稳定 softmax**：`e = expf_host(dot - max_score)`，累加 `sum_exp`，`inv_sum = 1.f / sum_exp`。
3. **加权求和**：逐 `dv` 维 `acc += sc[t] * to_f32(v)`, `oh = from_f32(acc * inv_sum)`。

`scores` 临时缓冲区（每个线程 `kvlen` 个 float）**由 launcher 用 `cudaMalloc` 分配**（`total * kvlen` 个 float），而不是用固定大小的局部数组——因为 `kvlen` 运行时才知道，且每个线程 `kvlen` 个 float 的局部数组会撑爆寄存器。线程数用 64（其他算子 256），控制寄存器压力。

## 7. 模型代码零改动

作业提示"修改模型代码支持 CUDA 推理"，但实际上 **`src/models/qwen2/` 一行没改**。这是作业 #3 埋的伏笔兑现了：

- [qwen2.cpp:66](../src/models/qwen2/qwen2.cpp#L66) 的 `copyIntoCache` 早已写成设备无关：`_device == CPU ? H2H : D2D`，追加 KV-Cache 时自动用设备间拷贝。
- [qwen2.cpp:49](../src/models/qwen2/qwen2.cpp#L49) 每个 `createTensor` 前都 `setDevice`。
- 作业 #3 的 C API（`llaisysQwen2ModelInfer` 里 argmax 索引用 `memcpy_sync(D2H)` 拷回主机，`Forward` 返回 logits 后 Python 按设备选 `H2H/D2H`）也是设备无关的。

所以作业 #4 只需把算子 + runtime 接上，模型层、采样层、Python 前端**原样复用**。这正是"设计成设备无关"的收益。

## 8. 构建与测试

```bash
# 打开 CUDA 支持并重新编译
xmake f --nv-gpu=y -cv
xmake
xmake install          # 拷贝 .so 到 python/llaisys/libllaisys/

# 1) Runtime API 测试
python test/test_runtime.py --device nvidia

# 2) 算子测试（每个算子一个脚本，全部带 --device nvidia）
python test/ops/add.py --device nvidia
python test/ops/argmax.py --device nvidia
python test/ops/embedding.py --device nvidia
python test/ops/linear.py --device nvidia
python test/ops/rms_norm.py --device nvidia
python test/ops/rope.py --device nvidia
python test/ops/self_attention.py --device nvidia
python test/ops/swiglu.py --device nvidia

# 3) 端到端推理（argmax，逐 token 对齐断言）
python test/test_infer.py --model <模型目录> --test --device nvidia
```

各算子测试脚本都支持 `--profile` 打印耗时（如 `test/ops/linear.py`）。

## 9. 心得与踩坑

1. **FMA 收缩是逐位对齐的头号杀手**：nvcc 默认 `-ffp-contract=fast` 会把 `a*b+c` 收缩成一条 FMA，而 FMA 只在最后舍入一次，与 CPU 的"先乘（舍入）再加（舍入）"在末位可能不同。`--fmad=false` 关掉收缩，GPU 的乘加才逐位等于 CPU。这个坑在 bf16 模型里尤其隐蔽——误差会逐层累积，最后 `argmax` 选错 token。

2. **`-rdc` 默认 true 会导致 device-link 被静默跳过**：xmake 默认开 relocatable device code，需要 `nvlink` 做 device-link，但最终的共享库由 gcc 编译、没有 .cu 文件，这一步被跳过，留下未定义的 device 符号。`set_values("cuda.rdc", false)` 让每个 .cu 自包含，绕开 device-link。这是"框架打包方式影响 CUDA 编译模式"的典型坑。

3. **"算对"和"逐位一致"是两个目标，本作业只要后者**：naive kernel（一元素一线程、顺序累加）性能远不如 cuBLAS/cuDNN，但位级一致。用 cuBLAS 反而对不齐——它的 tile 划分和累加顺序与 CPU 参考不同。**先对齐，再谈快**；性能优化是项目阶段的事，不是本作业。

4. **超越函数要逐个判定能否跨设备对齐**：`expf` 能用 `(float)exp((double)x)` 精确复现 glibc（correctly rounded）；`cosf`/`sinf` 不能（glibc 不是 correctly rounded），只能 host 端预计算表再上传。`sqrtf`/fp32 除法天然 correctly rounded 不用管。这套"逐函数判定"的方法论比任何单个 trick 都值钱。

5. **所有算术用 float32，只在元素边界转换**：不用 `__half`/`__nv_bfloat16` 的算术路径，因为它们的舍入/累加行为与 CPU 的"先转 float32 再算再转回"不一致。`bf16_t`/`fp16_t` 就是包了 `uint16_t` 的结构体，进出 kernel 都走 `to_f32`/`from_f32` 位运算。

6. **`from_f32` 的舍入模式必须与 CPU 逐位一致**：bf16 用 round-to-nearest-even，fp16 用截断——这跟 `types.hpp` 一字不差。任何一边舍入模式不同，转换结果就差 1 ulp，误差会放大。

7. **host 元数据要搬到 device**：`rearrange` 需要 shape/strides，但这些是 host 指针，必须 `cudaMalloc` + `cudaMemcpy` 上传，用完 `cudaFree`。kernel 不能解引用 host 指针（统一内存/UVA 之外），这是 CUDA 的基本盘，但写第一个非纯数据算子时容易忘。

8. **同步执行模型先跑通再说**：每个算子结尾 `cudaStreamSynchronize(0)`，保证和 CPU 一样同步。当前框架（context/runtime）就是同步模型，异步流水是后续优化项，不要在本作业引入复杂度。

9. **`CHECK_CUDA` 宏是救命稻草**：CUDA 错误默认是异步的，不检查就会在十几行之后的无关位置爆段错误。每个 runtime 调用和每个 kernel launch 后都 `CHECK_CUDA(cudaGetLastError())`，出错立刻定位到 file:line。

10. **设备无关设计让模型零改动**：作业 #3 的 `copyIntoCache`（`H2H/D2D` 自适应）、C API 的 `memcpy_sync(D2H)`、Python 的 `H2H/D2H` 拷贝——这些"为将来 GPU 做准备"的分支在作业 #4 全部兑现，模型层、采样层、前端一行没动。**写代码时就想清楚"哪些操作天然设备相关、哪些可以抽象成 runtime API"**，是异构框架复用的关键。
