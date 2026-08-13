# 作业 #2：算子（Ops）实现笔记

## 1. 作业概览

本作业要求实现 7 个 CPU 算子的 C++ 后端，使它们至少支持 **Float32、Float16、BFloat16** 三种数据类型，并通过 `test/ops/` 下的测试。这 7 个算子正是大模型（DeepSeek-R1-Distill-Qwen-1.5B）前向推理的核心组成，是作业 #3 的基础。

| 任务 | 函数 | 语义 |
|------|------|------|
| 2.1 | `argmax(max_idx, max_val, vals)` | 取最后一维的最大值及其索引 |
| 2.2 | `embedding(out, index, weight)` | 按 `index` 从 2D `weight` 中 gather 行 |
| 2.3 | `linear(out, in, weight, bias)` | 全连接 $Y = XW^T + b$ |
| 2.4 | `rms_norm(out, in, weight, eps)` | 逐行 RMS 归一化 |
| 2.5 | `rope(out, in, pos_ids, theta)` | 旋转位置编码 |
| 2.6 | `self_attention(attn_val, q, k, v, scale)` | 因果自注意力（含 GQA） |
| 2.7 | `swiglu(out, gate, up)` | 逐元素 `up * silu(gate)` |
| 2.8 | `python test/ops/*.py` | 运行全部算子测试 |

每个算子都以「**`op.hpp` / `op.cpp` 分发层 + `cpu/*.cpp` 实现层**」的结构组织，目录布局与参考算子 `add` 完全一致：

```
src/ops/<name>/
├── op.hpp          # 声明 namespace llaisys::ops 中的算子入口
├── op.cpp          # 参数校验 + 设备分发（含 NVIDIA 预留分支）
└── cpu/
    ├── <name>_cpu.hpp   # 声明 namespace llaisys::ops::cpu 的 CPU 入口
    └── <name>_cpu.cpp   # 模板化的实际计算
```

> 本实现还顺手完成了头文件与 C API 中已声明的 `rearrange` 算子（把任意步长的源张量拷成连续张量），作业 #3 的 KV-Cache 需要用到，详见 [第 7 节](#7-附带实现rearrange)。

## 2. 背景：算子代码如何组织、编译、链接、暴露给 Python

动手前先弄清"算子代码是怎么跑起来的"，作业明确要求阅读 `src/ops/add/` 理解这条链路。以 `add` 为例：

### 2.1 两层结构：分发层与实现层

- **`src/ops/add/op.cpp`**（分发层）只做三件事：**校验**（同设备、同形状、同 dtype、连续）、**取维度**、**按设备分发给 CPU / NVIDIA 实现**。核心模板：

```cpp
// always support cpu calculation
if (c->deviceType() == LLAISYS_DEVICE_CPU) {
    return cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
}

llaisys::core::context().setDevice(c->deviceType(), c->deviceId());
switch (c->deviceType()) {
case LLAISYS_DEVICE_CPU:
    return cpu::add(...);            // 与上面同样的调用
#ifdef ENABLE_NVIDIA_API
case LLAISYS_DEVICE_NVIDIA:
    TO_BE_IMPLEMENTED();             // 作业 #4 填这里
    return;
#endif
default:
    EXCEPTION_UNSUPPORTED_DEVICE;
}
```

**关键点：**

- **CPU 直接提前返回**，省去 `setDevice`。后面 `switch` 里的 CPU 分支是给"更严谨的设备上下文管理"留的模板，两者调用同一函数。
- `#ifdef ENABLE_NVIDIA_API` 由根 `xmake.lua` 里的 `--nv-gpu=y` 选项控制，默认不编译 NVIDIA 分支（见 [README_ZN.md:332](../README_ZN.md#L332)）。这就是作业 #4 接 CUDA 时只需要填充 `case LLAISYS_DEVICE_NVIDIA` 分支 + 新建 `nvidia/` 子目录的原因。
- 校验宏（`CHECK_SAME_DEVICE / CHECK_SAME_SHAPE / CHECK_SAME_DTYPE / ASSERT / CHECK_ARGUMENT`）都在 [src/utils/check.hpp](../src/utils/check.hpp)，失败会打印带文件行号的错误信息并抛出异常，是让测试报错可读的关键。

- **`src/ops/add/cpu/add_cpu.cpp`**（实现层）**只处理原始字节指针 + dtype 枚举**，不做任何张量逻辑：

```cpp
template <typename T>
void add_(T *c, const T *a, const T *b, size_t numel) { ... }

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return add_(reinterpret_cast<float *>(c), ...);
    case LLAISYS_DTYPE_BF16:
        return add_(reinterpret_cast<llaisys::bf16_t *>(c), ...);
    case LLAISYS_DTYPE_F16:
        return add_(reinterpret_cast<llaisys::fp16_t *>(c), ...);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
```

**关键点：** 外层是"dtype 枚举 → 模板实例化"的 `switch` 分发；内层模板统一以 `T` 写算法。新增数据类型只需加一个 `case`。7 个算子全部沿用这套模板，见 [第 5 节](#5-多数据类型支持)。

### 2.2 编译：glob 规则自动收编 cpu 子目录

[xmake/cpu.lua](../xmake/cpu.lua) 里 CPU 算子目标是这样收集源文件的：

```lua
target("llaisys-ops-cpu")
    ...
    add_files("../src/ops/*/cpu/*.cpp")
```

`src/ops/<name>/cpu/*.cpp` 被通配符自动匹配。**这意味着新建 `cpu/` 目录 + 源文件即可参与编译，无需改动任何 xmake 文件**——本作业 8 个 `cpu/` 子目录（含 `add`）都是这样被自动构建的。上层 `llaisys-ops`（`src/ops/*/*.cpp`，即各 `op.cpp`）依赖 `llaisys-ops-cpu`，再由最终 `llaisys` 共享库目标串联所有静态库。

### 2.3 暴露给 Python：C API + ctypes 双层包装

算子不是直接被 Python 调用的，中间隔了两层：

1. **C API 层** [src/llaisys/ops.cc](../src/llaisys/ops.cc)：声明 `extern "C"` 的 `llaisysAdd / llaisysArgmax / ...` 函数，把不透明句柄 `llaisysTensor_t` 解包成内部 `tensor_t` 再调用命名空间函数：

   ```c
   void llaisysArgmax(llaisysTensor_t max_idx, llaisysTensor_t max_val, llaisysTensor_t vals) {
       llaisys::ops::argmax(max_idx->tensor, max_val->tensor, vals->tensor);
   }
   ```

2. **Python 层**：
   - [python/llaisys/libllaisys/ops.py](../python/llaisys/libllaisys/ops.py) 的 `load_ops(lib)` 用 ctypes 声明每个 C 函数的 `argtypes / restype`；
   - [python/llaisys/ops.py](../python/llaisys/ops.py) 的 `Ops` 类提供 Python 风格的静态方法，测试里即 `llaisys.Ops.argmax(...)`。

所以给框架加一个算子 = 写 `op.cpp` + `cpu/*.cpp` + 在 `ops.cc`、两个 `ops.py` 里各补一段声明。本作业的 7 个算子在这三层都已就位。

## 3. 构建与测试

```bash
# 构建 C++ 后端（cpu.lua 的 glob 会自动编译新增的 cpu/ 目录）
xmake
xmake install
pip install ./python/        # 本项目 Python 在 .venv 中：.venv/bin/pip install ./python/

# 运行算子测试（逐个算子，与 CI 一致）
.venv/bin/python test/ops/add.py
.venv/bin/python test/ops/argmax.py
.venv/bin/python test/ops/embedding.py
.venv/bin/python test/ops/linear.py
.venv/bin/python test/ops/rms_norm.py
.venv/bin/python test/ops/rope.py
.venv/bin/python test/ops/self_attention.py
.venv/bin/python test/ops/swiglu.py
```

> 注意：`xmake install` 会把共享库拷贝到 `python/llaisys/libllaisys/`（见根 [xmake.lua](../xmake.lua) 的 `after_install`），Python 包读的就是这份 `.so`。**改了 C++ 代码必须重新 `xmake install` 才能让测试用上新实现。**

CI（[.github/workflows/build.yaml](../.github/workflows/build.yaml)）的 Assignment-2 步骤正是逐个运行上面 8 个 `test/ops/*.py`。README 里提到的 `test/test_ops.py` 在本仓库中已拆分为 `test/ops/` 下的独立脚本。

## 4. 任务逐项实现

### 4.1 任务 2.1：`argmax`

把 `vals` 最后一维归约成最大值和最大索引。作业要求"暂时假设 1D"（`max_idx` / `max_val` 都是单元素），实现泛化成了"**沿最后一维归约**"，因此对任意 `(…, n)` 形状都成立：

```cpp
size_t n = vals->shape().back();
size_t outer = vals->numel() / n;   // 前面所有维度的乘积
```

核心循环（[argmax_cpu.cpp](../src/ops/argmax/cpu/argmax_cpu.cpp)）：

```cpp
template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t outer, size_t n) {
    for (size_t i = 0; i < outer; i++) {
        const T *row = vals + i * n;
        size_t idx = 0;
        float best = llaisys::utils::cast<float>(row[0]);
        for (size_t j = 1; j < n; j++) {
            float v = llaisys::utils::cast<float>(row[j]);
            if (v > best) { best = v; idx = j; }
        }
        max_idx[i] = static_cast<int64_t>(idx);
        max_val[i] = row[idx];
    }
}
```

**关键点：**

- **`v > best` 是严格大于**，遇到相等元素保留靠前的下标，这与 PyTorch `torch.max` 返回第一个最大索引的语义一致，保证索引结果与参考精确一致。
- **比较与"写回"分离**：找索引时用 `cast<float>` 比较（fp16/bf16 转 float 再比，避免低位宽类型比较误差），写 `max_val` 时直接存原始元素 `row[idx]`，保证值就是输入里那个元素。
- `max_idx` 必须是 `int64`，`max_val` 与 `vals` 同 dtype；`max_idx->numel() == outer` 作为形状断言。
- 测试断言是 `check_equal(max_val, strict=True) or check_equal(max_idx, strict=True)`——值或索引其一精确一致即可，实现两者都能保证。

### 4.2 任务 2.2：`embedding`

`out[i, :] = weight[index[i], :]`，即按 1D `index` 从 2D `weight` 中复制行。实现用 `std::memcpy` 每行搬一块：

```cpp
if (idx < 0 || idx >= static_cast<int64_t>(num_embeddings)) {
    throw std::out_of_range("Embedding: index out of range: " + std::to_string(idx) + ...);
}
std::memcpy(out + i * embedding_dim, weight + idx * embedding_dim,
            embedding_dim * sizeof(T));
```

**关键点：**

- **index 越界防护**：作业只要求 Int64，实现额外把 I32/I64/U32/U64 四种整数类型都接进分发 `switch`，并在读行前做范围检查抛 `std::out_of_range`——防止越界读到任意内存（gather 类算子的常见隐患）。
- `index` 按自身 dtype 重新解释读取，统一提升为 `int64_t` 后再校验。
- 形状关系严格校验：`weight` 2D、`out` 为 `(*index_shape, embedding_dim)`、`out->shape().back() == weight->shape()[1]`。
- 纯数据搬移，测试用 `check_equal(strict=True)` 逐位精确比对。

### 4.3 任务 2.3：`linear`

$Y = XW^T + b$，`out` 形状 `[M, N]`，`in` 形状 `[M, K]`，`weight` 形状 **`[N, K]`**。**权重没有预转置**，是行主序存储的"`W`"本身，所以要按转置语义取第 `n` 个输出神经元对应的权重行：

```cpp
#pragma omp parallel for collapse(2) schedule(static)
for (size_t m = 0; m < M; m++) {
    for (size_t n = 0; n < N; n++) {
        const T *x = in + m * K;
        const T *w = weight + n * K;      // W^T 的第 n 行 = W 的第 n 行，行内是 K
        float acc = 0.f;
        for (size_t k = 0; k < K; k++) {
            acc += llaisys::utils::cast<float>(x[k]) * llaisys::utils::cast<float>(w[k]);
        }
        if (bias != nullptr) acc += llaisys::utils::cast<float>(bias[n]);
        out[m * N + n] = llaisys::utils::cast<T>(acc);
    }
}
```

**关键点：**

- **隐式转置**：`out[m,n] = Σ_k in[m,k] * weight[n,k]`，权重以 `n*K + k` 索引（行主序），内积自然完成 $W^T$。这是"权重没转置，计算中自行处理"的落法。
- **`bias` 可空**：签名是 `tensor_t bias`（裸指针语义），`bias ? bias->data() : nullptr` 传入；为 `nullptr` 则跳过加法。校验时只有非空才检查维度/dtype/连续。
- **float 累加**：fp16/bf16 的乘累加在 float 中做，最后一次性 `cast<T>` 写回，避免低位宽累加误差。测试对 f16/bf16 的容差是 1e-3/1e-2，这种写法能稳定通过。
- **OpenMP 并行**：`#pragma omp parallel for collapse(2)`。注意本仓库 xmake 并未打开 `-fopenmp`（`_OPENMP` 未定义），因此该 pragma 实际是**休眠的**（配合 `-Wno-unknown-pragmas` 不会告警）；一旦开启 OpenMP 即可自动并行。这是"预留的优化位"。
- 这是 7 个算子中计算量最大的（测试含 `(512,4096)@(4096,4096)`）。

### 4.4 任务 2.4：`rms_norm`

对每一行（长度为 $d$）：

$$Y_i = W_i \cdot \frac{X_i}{\sqrt{\frac{1}{d}\sum_j X_j^2 + \epsilon}}$$

实现是**两趟**：先扫一遍求行内平方和，再扫一遍做归一化和缩放（[rms_norm_cpu.cpp](../src/ops/rms_norm/cpu/rms_norm_cpu.cpp)）：

```cpp
float sum_sq = 0.f;
for (size_t i = 0; i < d; i++) {
    float v = llaisys::utils::cast<float>(x[i]);
    sum_sq += v * v;
}
float mean_sq = sum_sq / static_cast<float>(d);
float inv = 1.f / std::sqrt(mean_sq + eps);   // 把除法转成一次乘法
for (size_t i = 0; i < d; i++) {
    float v = llaisys::utils::cast<float>(x[i]);
    float w = llaisys::utils::cast<float>(weight[i]);
    y[i] = llaisys::utils::cast<T>(v * inv * w);
}
```

**关键点：**

- 数学上先用 `rsqrt`（`1/sqrt`）把每行的一次除法换成一个标量 `inv`，内层只剩乘加，与 PyTorch 参考（`torch.rsqrt`）路径一致。
- `eps` 在分母里先加后开方，避免除零。
- 权重是 1D、长度 = 行宽 `d`；三张量需同 dtype。
- 单行可全行内并行但当前按行串行，大形状 `(512, 4096)` 直接跑也能通过容差（f32 1e-5）。

### 4.5 任务 2.5：`rope`（RoPE）⭐

输入 `in` 形状 `[seqlen, nhead, d]`，把每行分成前/后两半 $\mathbf{a}$、$\mathbf{b}$（各 $d/2$），按位置 `p_i` 旋转：

$$\phi_{i,j} = \frac{p_i}{\theta^{2j/d}},\qquad
a'_{i,j} = a_{i,j}\cos\phi - b_{i,j}\sin\phi,\qquad
b'_{i,j} = b_{i,j}\cos\phi + a_{i,j}\sin\phi$$

实现（[rope_cpu.cpp](../src/ops/rope/cpu/rope_cpu.cpp)）里有本作业最重要的一个**数值精度坑**：

```cpp
// den[j] = theta^(2j / d)，必须用 float32 计算，与 PyTorch 参考一致。
// 若用 double 计算，在大角度（pos 很大、j 很小）时误差会被 sin/cos 放大，
// 超出测试容差。
std::vector<float> den(half);
for (size_t j = 0; j < half; j++) {
    float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(d);
    den[j] = powf(theta, exponent);
}
...
float p = static_cast<float>(pos_ids[s]);      // pos_ids 是 int64
float phi = p / den[j];                        // 与 torch 的 float32 除法一致
float c = cosf(phi), sn = sinf(phi);
float ap = a * c - b * sn;
float bp = b * c + a * sn;
yh[j] = llaisys::utils::cast<T>(ap);
yh[j + half] = llaisys::utils::cast<T>(bp);
```

**关键点：**

- **float32 纪律**：PyTorch 参考 `freqs = positions / (theta ** (2 * i / d))` 全程在 float32 求值。若 C++ 侧把频率基底 `den[j]` 用 `double` 算、`powf` 换 `pow`，长序列（pos 达 1024，j 小时角度是几百弧度）下极小频率误差会被 `sin/cos` 放大，f32 容差 1e-4 会挂。**对齐参考的实现路径，而不是追求"更高精度"，是这类对比测试的关键。**
- `pos_ids` 是 int64，转成 `float` 参与角度计算；`phi` 用 `p / den[j]`（与 torch `positions / freqs` 同构）。
- 输出写回位置：`a'` 写前半 `yh[j]`，`b'` 写后半 `yh[j + half]`——与原向量 **原地（in-place）** 布局一致，作业 #3 里 `rope` 就是直接在 q/k 张量上原地做。
- 测试小形状 `(2,1,4)` 用 `pos 0..1`，大形状 `(512,4,4096)` 用 `pos 512..1023`（模拟续写阶段的位置），两个都测。

### 4.6 任务 2.6：`self_attention` ⭐

$$A = QK^\top \cdot scale,\qquad Y = \mathrm{softmax}_{\text{causal}}(A)\cdot V$$

这是最复杂的一个算子，三个易错点：**因果掩码与 KV-Cache 的偏移**、**GQA 的 head 分组**、**数值稳定 softmax**。

- `q`：`[qlen, nh, dk]`；`k`/`v`：`[kvlen, nkvh, dk/dv]`（kvlen 可大于 qlen，因为 k/v 可能是**预先填充了历史 token 的 KV-Cache**）。
- `nh` 是 `nkvh` 的整数倍（GQA），每组 `group = nh / nkvh` 个查询头共享一个 KV 头。

```cpp
size_t group = nh / nkvh;
std::vector<float> scores(kvlen);                 // 复用缓冲区
for (size_t i = 0; i < qlen; i++) {
    ptrdiff_t last = static_cast<ptrdiff_t>(i) + static_cast<ptrdiff_t>(kvlen - qlen); // 因果上界
    for (size_t h = 0; h < nh; h++) {
        size_t hk = h / group;                    // GQA：查询头 → KV 头
        const T *qh = q + (i * nh + h) * dk;
        const T *kh_base = k + hk * dk;           // k[0, hk, :]
        const T *vh_base = v + hk * dv;           // v[0, hk, :]
        T *oh = out + (i * nh + h) * dv;

        // 1) 只对可见 key 算缩放点积，并记录最大值
        float max_score = -INFINITY;
        size_t valid = 0;
        for (size_t j = 0; j < kvlen; j++) {
            if (static_cast<ptrdiff_t>(j) > last) break;   // 之后被因果掩码遮住
            const T *kj = kh_base + j * nkvh * dk;         // k[j, hk, :]
            float dot = 0.f;
            for (size_t c = 0; c < dk; c++)
                dot += llaisys::utils::cast<float>(qh[c]) * llaisys::utils::cast<float>(kj[c]);
            dot *= scale;
            scores[valid++] = dot;
            if (dot > max_score) max_score = dot;
        }

        // 2) 数值稳定 softmax：减最大值再 exp
        float sum_exp = 0.f;
        for (size_t t = 0; t < valid; t++) {
            float e = std::exp(scores[t] - max_score);
            scores[t] = e;
            sum_exp += e;
        }
        float inv_sum = (sum_exp > 0.f) ? 1.f / sum_exp : 0.f;

        // 3) 加权求和 V
        for (size_t c = 0; c < dv; c++) {
            float acc = 0.f;
            for (size_t t = 0; t < valid; t++) {
                const T *vj = vh_base + t * nkvh * dv;     // 可见 key 正是前 valid 个
                acc += scores[t] * llaisys::utils::cast<float>(vj[c]);
            }
            oh[c] = llaisys::utils::cast<T>(acc * inv_sum);
        }
    }
}
```

**关键点：**

1. **因果上界 `last = i + (kvlen - qlen)`**：查询 `i` 能看到 key 下标 `j ≤ i + (kvlen - qlen)`。当 `kvlen == qlen` 时退化为 `j ≤ i`（标准下三角）；当 k/v 是含历史 token 的 KV-Cache 时，`kvlen - qlen` 就是历史长度，每个新 query 能看到全部历史 + 自己。这与 PyTorch 参考 `torch.ones(L, S).tril(diagonal=S-L)` 完全一致。
2. **GQA 头映射**：`hk = h / group`，且 KV 张量按 `j * nkvh * dk` 跨 key、按 `hk * dk` 定位头——**两套 stride 混用时最容易错**，一个是跨 key 的 stride（`nkvh * dk`），一个是头内基址（`hk * dk`）。`nh % nkvh == 0` 在分发层就断言。
3. **数值稳定 softmax**：先扫出 `max_score`，再做 `exp(x - max)`，避免点积 `* scale` 后过大导致的溢出/精度问题，也与 torch softmax 对齐。
4. **`scores` 缓冲复用**：一次 `std::vector<float>(kvlen)` 分配，循环内覆盖使用，避免每头每 query 反复 malloc。
5. 测试覆盖 `(qlen, kvlen) = (2, 2)` 与 **(5, 11)**（含 KV-Cache 前缀偏移）以及 GQA `nh=4, nkvh=2`。

### 4.7 任务 2.7：`swiglu`

逐元素 `out = up * silu(gate)`，`silu(x) = x / (1 + e^{-x})`。三个张量形状相同，直接按 `numel` 平铺（[swiglu_cpu.cpp](../src/ops/swiglu/cpu/swiglu_cpu.cpp)）：

```cpp
for (size_t i = 0; i < numel; i++) {
    float g = llaisys::utils::cast<float>(gate[i]);
    float u = llaisys::utils::cast<float>(up[i]);
    float silu = g / (1.f + std::exp(-g));
    out[i] = llaisys::utils::cast<T>(u * silu);
}
```

**关键点：**

- `silu` 与 `sigmoid(g) * g` 等价，写法上**先在 float 里算指数再整体除**，与 PyTorch 参考 `gate / (1 + exp(-gate.float()))` 的运算顺序一致，f16/bf16 下误差更小。
- 分发层用 `CHECK_SAME_SHAPE` + `CHECK_SAME_DTYPE` + 连续断言后，实现层只需 `numel`，不需要任何维度逻辑。

### 4.8 任务 2.8：测试结果

在 `.venv` 环境下运行 8 个算子测试（与 CI 的 Assignment-2 步骤一致），**全部通过**：

```
Testing Ops.add on cpu             ... Test passed!
Testing Ops.argmax on cpu          ... Test passed!
Testing Ops.embedding on cpu       ... Test passed!
Testing Ops.linear on cpu          ... Test passed!
Testing Ops.rms_norm on cpu        ... Test passed!
Testing Ops.rope on cpu            ... Test passed!
Testing Ops.self_attention on cpu  ... Test passed!
Testing Ops.swiglu on cpu          ... Test passed!
```

每个测试都覆盖 f32 / f16 / bf16 三种 dtype，以及一组小形状（快速验证正确性）+ 一组贴近真实模型的大形状（验证可扩展性，如 `(512, 4096)`、`(512, 4, 4096)`）。

## 5. 多数据类型支持

作业要求"**至少支持 Float32、Float16、BFloat16**"。统一套路是两层：

1. **外层 dtype 分发**：`switch (type)` 按 `LLAISYS_DTYPE_F32 / LLAISYS_DTYPE_BF16 / LLAISYS_DTYPE_F16` 分别 `reinterpret_cast` 成 `float * / llaisys::bf16_t * / llaisys::fp16_t *` 后调用模板实例，`default` 抛 `EXCEPTION_UNSUPPORTED_DATATYPE`。
2. **内层模板统一算法**：模板参数 `T` 覆盖三种类型，所有中间计算都 `llaisys::utils::cast<float>(x)` 提升到 float 做，写回时 `cast<T>` 降回原类型。

`cast` 模板（[src/utils/types.hpp](../src/utils/types.hpp)）对 `fp16_t`/`bf16_t` 与 `float` 之间的互相转换走专门的位运算实现（[src/utils/types.cpp](../src/utils/types.cpp)），其余类型退化为 `static_cast`。**fp16/bf16 在框架里是 2 字节的自定义 POD 结构体**（`struct { uint16_t _v; }`），不是语言内建类型，所以必须经 `cast` 到 float 才能参与运算——这也解释了为什么所有算子模板里第一件事都是 `cast<float>`。

> 对 linear / self_attention 这类**累加型**算子，"先提升到 float 累加、最后降回"还顺带解决了低精度累加误差和溢出问题，是能过 1e-3 / 1e-2 容差的关键。

## 6. 测试框架如何验证

- 测试（如 [test/ops/linear.py](../test/ops/linear.py)）用 `random_tensor` 生成一对**内容完全相同的 torch 张量与 LLAISYS 张量**（torch 负责参考实现，LLAISYS 张量作为算子输出），调用 `llaisys.Ops.xxx` 后与 `torch.xxx` 参考比对。
- 比对函数 `check_equal`（[test_utils.py](../test/test_utils.py)）：先校验 shape / dtype，再用 `torch.as_strided` 在零张量上按 LLAISYS 张量的 shape/strides 构造同布局视图，一次 `memcpy` 拷入后 `torch.allclose`（或 `torch.equal`，strict 模式）。
- 各 dtype 容差（`atol`/`rtol`）由每个测试自行指定：

| dtype | argmax / embedding | linear / rms_norm / self_attention / swiglu | rope |
|-------|--------------------|---------------------------------------------|------|
| f32   | `strict`（精确）    | 1e-5 / 1e-5                                 | 1e-4 / 1e-4 |
| f16   | `strict`            | 1e-3 / 1e-3                                 | 1e-3 / 1e-3 |
| bf16  | `strict`            | 1e-2 / 1e-2                                 | 1e-2 / 1e-2 |

可以看出容差与位宽成正比（bf16 只有 8 位尾数，容差最松）；argmax/embedding 是索引/拷贝类算子，要求逐位精确。

## 7. 附带实现：`rearrange`

`rearrange` 不在作业 #2 任务清单里，但头文件与 C API（`llaisysRearrange`）已声明，且作业 #3 的 KV-Cache 需要它把非连续视图拷回连续布局，于是顺手实现（[rearrange_cpu.cpp](../src/ops/rearrange/cpu/rearrange_cpu.cpp)）：

```cpp
// 源张量任意 strides，目标 out 必须连续；用里程表逐坐标迭代：
// in_offset += coord[d] * strides[d] * esize;  每个逻辑元素拷 esize 字节
std::vector<size_t> coord(ndim, 0);
for (size_t e = 0; e < total; e++) {
    ptrdiff_t in_offset = 0;
    for (size_t d = 0; d < ndim; d++)
        in_offset += static_cast<ptrdiff_t>(coord[d]) * strides[d] * static_cast<ptrdiff_t>(esize);
    std::memcpy(out + out_idx * esize, in + in_offset, esize);
    // 行主序递增坐标：最内层先溢出
}
```

它本质是"**按逻辑坐标从带步长源张量 gather 到连续目标**"，与作业 #1 里 `contiguous()` 的逐元素搬运是同一思路，只是推广到任意 ndim 并用 `memcpy` 按元素搬。因为是通用工具（非 dtype 运算），实现直接操作 `std::byte`，内部按 `dsize(type)` 计算字节步长，无需模板展开。

## 8. 心得与踩坑

1. **"对齐参考实现路径"比"追求更高精度"更重要**：对比测试（与 PyTorch 参考比）测的是**实现与参考是否一致**，不是真实值是否更准。rope 里频率基底必须用 float32 而非 double 就是这个道理——double 在数学上"更对"，却会挂掉容差。**看 torch 参考代码里每一处运算的 dtype 与顺序，照搬。**

2. **低精度算子的命门是累加**：所有累加型算子（linear、self_attention、rms_norm）一律 `cast<float>` 累加、最后 `cast<T>` 写回。既保证 f16/bf16 能过容差，又避免溢出。而 swiglu 这种单次运算则要注意运算顺序与 torch 一致（先 `exp` 再除）。

3. **注意"隐式转置"和"两套 stride"**：linear 的 weight 是行主序的 `W`，用 `n*K + k` 索引实现 $W^T$；self_attention 的 KV 张量同时要按 key 跳（`j * nkvh * dk`）和按头定位（`hk * dk`）。这类"数据布局隐含在索引公式里"的代码，写错最隐蔽，靠 test 里带 GQA（4 头共享 2 个 KV 头）+ KV-Cache 前缀偏移（qlen=5, kvlen=11）的组合才能暴露。

4. **把掩码写清楚**：因果 self-attention 的"每行能看多少 key"是 `i + (kvlen - qlen)`，不是 `i`。`kvlen` 可能是含历史 token 的 KV-Cache。先在注释里写清语义再写循环，否则容易写成朴素下三角。

5. **分发层的校验是免费的调试器**：`CHECK_SAME_DEVICE / CHECK_SAME_DTYPE / ASSERT / CHECK_ARGUMENT` 全部带文件名行号。测试失败时，参数不合法会先抛语义明确的异常，而不是进内核算出一堆 garbage。每个 op.cpp 开头认真校验 shape/dtype/连续性，收益远大于代价。

6. **CPU 实现层保持"哑"**：`cpu::xxx` 只收裸指针 + dtype + 维度，不碰 `Tensor` 对象。这样同一份内核在作业 #4 接 NVIDIA 时，可以原样复用到 CUDA kernel 的 launch 逻辑里，只需换数据通路。

7. **构建几乎零配置**：`add_files("../src/ops/*/cpu/*.cpp")` 的 glob 让新增 `cpu/` 目录即自动参与编译；但**改完必须 `xmake install`** 重新拷贝 `.so`，Python 测试才吃得到新代码。CI 在 Windows 与 Ubuntu 两平台跑同一套流程。
