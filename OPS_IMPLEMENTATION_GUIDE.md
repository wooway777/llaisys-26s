# LLAISYS 算子实现指南

> 总结当前 7 个算子的实现要点，作为后续作业（CUDA 移植等）的参考。
> 作业 #2 要求实现 argmax / embedding / linear / rms_norm / rope / self_attention / swiglu 的 CPU 版本，至少支持 F32、F16、BF16。

---

## 1. 前后端分离架构

每个算子的代码组织是"前端 + 后端"两层：

```
src/ops/<op>/
├── op.hpp            # 命名空间 llaisys::ops 下的入口声明
├── op.cpp            # 【前端】设备无关：解析 Tensor + 校验 + 设备分发
└── cpu/
    ├── <op>_cpu.hpp  # 命名空间 llaisys::ops::cpu 下的后端声明
    └── <op>_cpu.cpp  # 【后端】CPU 实现：dtype 分发 + 数值计算
```

职责划分：

| 层 | 职责 | 特点 |
|---|---|---|
| 前端 `op.cpp` | 解析 Tensor 元数据、参数校验、设备分发 | 设备无关，代码几乎各算子相同 |
| 后端 `cpu/*.cpp` | 按 dtype 分发到模板、执行数值计算 | 设备相关，不同设备实现不同 |

前端只认 `tensor_t`，后端只认裸指针。前端校验完成后，把信息"解包"成后端能用的形式传下去。

---

## 2. 前端 op.cpp：校验四步 + 设备分发

### 2.1 四步校验

**① 设备一致性 + 连续性**

```cpp
CHECK_SAME_DEVICE(out, in, weight);          // 同一设备
ASSERT(out->isContiguous() && in->isContiguous() && ...,
       "op: all tensors must be contiguous.");
```

- 可选参数（如 linear 的 bias）存在时才参与校验：`if (bias != nullptr) { CHECK_SAME_DEVICE(out, bias); }`
- 连续性约束是当前实现的简化假设，并非永久限制。

**② 维度与形状逻辑关系**

```cpp
// 先验每个张量的维度数
CHECK_ARGUMENT(in->ndim() == 2, "op: in must be 2-D.");
CHECK_ARGUMENT(weight->ndim() == 1, "op: weight must be 1-D.");

// 再验张量之间的形状关系（这是每算子的"语义核心"）
CHECK_SAME_SHAPE(out->shape(), in->shape());                    // rms_norm: out == in
CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1], "...");    // rms_norm: weight 长 == 列数
CHECK_ARGUMENT(out->shape()[0] == in->shape()[0], "...");       // linear: 行对齐
CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0], "...");   // linear: 列对齐
```

形状关系来自算子的数学定义（linear 的 `[M,K]×[K,N]=[M,N]`、embedding 的 `out[i,:]=weight[index[i],:]` 等）。

**③ dtype 一致性 + 跨类型匹配规则**

```cpp
// 一般情况：所有张量同 dtype
CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

// 特殊情况：存在"类型不同但合法"的跨类型规则，需单独校验
//   argmax:    max_idx 必须 i64，max_val 必须同 vals
//   embedding: index 必须 i64，out 必须同 weight
CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64, "...");
CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
```

关键点：dtype 校验**不等于**"全部相同"。含 index/idx 张量的算子，索引张量恒为 i64，其他张量才要求同 dtype。

**④ 补充校验**

按算子语义补充：如 argmax 要求输出为长度 1 的 1D 张量（对齐 PyTorch `keepdim=True`）。

### 2.2 设备分发

```cpp
// CPU 快速路径：最常见设备，避免进入 setDevice + switch
if (out->deviceType() == LLAISYS_DEVICE_CPU) {
    return cpu::xxx(out->data(), ..., out->dtype(), M, K, N);
}

// 其他设备：切换设备上下文后按类型分发
llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
case LLAISYS_DEVICE_NVIDIA:
    TO_BE_IMPLEMENTED();
    return;
#endif
default:
    EXCEPTION_UNSUPPORTED_DEVICE;
}
```

**注意：这里也有一个 switch，它是设备级分发（选后端），和 cpu 文件里 dtype 级分发（选模板）是两回事。**

### 2.3 前端→后端的契约

```cpp
cpu::linear(out->data(),           // 输出裸指针
            in->data(),            // 输入裸指针
            weight->data(),        // 权重裸指针
            bias == nullptr ? nullptr : bias->data(),  // 可选 bias
            out->dtype(),          // dtype 标识
            out->shape()[0],       // M
            in->shape()[1],        // K
            out->shape()[1]);      // N
```

- 前端把 `Tensor` 解包为 **裸指针 + dtype + 维度数字** 传给后端。
- 后端**信任**这些数字，不再校验——越界等风险由前端校验兜底。
- 因此后端接口不接收完整 `Tensor` 对象：后端只关心内存和计算，不需要 shape/strides/Storage/device 这些元数据，耦合更轻、接口更接近底层 kernel。

---

## 3. 后端 cpu/*.cpp：dtype 分发

### 3.1 什么时候需要 dtype 分发

**需要**：涉及数值计算（加减乘除、sqrt、exp、比较等）的算子。因为 `fp16_t`/`bf16_t` 是自定义结构体，**没有原生的 `+`、`*`、`sqrt` 等运算符/数学函数**，必须按类型处理。

**不需要**：纯搬运字节、无数值运算的算子。典型是 embedding——它只按行 `memcpy`，只关心每行字节数 `dim * dsize(dtype)`，不需要知道元素是什么类型。

### 3.2 两阶段分发模式（数值型算子）

**① 模板函数承载核心计算**

```cpp
template <typename T>
void linear_(T *out, const T *in, const T *weight, ...) {
    for (...) {
        float sum = 0.0f;
        for (...) {
            sum += llaisys::utils::cast<float>(in[...])
                 * llaisys::utils::cast<float>(weight[...]);
        }
        out[...] = llaisys::utils::cast<T>(sum);   // 关键：算完降回 T
    }
}
```

**② switch 按 dtype 实例化模板**

```cpp
void linear(std::byte *out, ..., llaisysDataType_t dtype, ...) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out), ...);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out), ...);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out), ...);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
```

- `std::byte*` 通过 `reinterpret_cast<T*>` 恢复成具体类型指针。
- switch 覆盖 F32/F16/BF16 是作业 #2 的硬性要求，测试会跑这三种 dtype。
- 每个支持的类型都必须有 case，否则该 dtype 测试挂掉。

### 3.3 关键：FP16/BF16 的中间计算用 float

```cpp
// fp16/bf16 没有原生数学函数支持
const float x = llaisys::utils::cast<float>(in[...]);   // 升 float
const float w = llaisys::utils::cast<float>(weight[...]);
out[...] = llaisys::utils::cast<T>(x * scale * w);       // 降回 T
```

原因：
1. `fp16_t`/`bf16_t` 只是包了 `uint16_t` 的结构体，编译器不认识怎么算；
2. 低精度在累加/开方/指数中误差会累积，float 中间计算更稳；
3. `cast<T>` 的完整方向转换在 `src/utils/types.hpp` 中提供。

**特殊注意（argmax）**：数值比较用 float 可以，但**写回 max_val 时必须写原始低精度值**，不能把 float 转回去——否则引入额外精度误差，`strict=True`（torch.equal 逐位比较）会挂。

---

## 4. 各算子实现状态参考

| 算子 | 是否 dtype 分发 | 后端实现方式 | 关键点 |
|---|---|---|---|
| argmax | ✅ 是 | 模板 + switch | 比较用 float，写回保留原始 T；max_idx 是 i64 |
| embedding | ❌ 否 | 纯 memcpy | 只算 `row_bytes = dim * dsize(dtype)`；index 转 `int64_t*` 读行号 |
| linear | ✅ 是 | 模板 + switch | 用索引 `weight[n*K+k]` 实现逻辑转置，不调用 permute；bias 可选 |
| rms_norm | ✅ 是 | 模板 + switch | 两遍扫描；先 `sum/D` 再 `+eps`；scale 整行共用，weight 逐特征 |
| rope | ✅ 待实现 | — | 3D 张量；sin/cos 用 float；按位置旋转 a/b 半部分 |
| swiglu | ✅ 待实现 | — | 逐元素 `up * sigmoid(gate)`，sigmoid 用 `std::exp` |
| self_attention | ✅ 待实现 | — | 最复杂：Q·K^T·scale → causal softmax → ·V；GQA repeat_interleave |

---

## 5. 通用要点速查

1. **两个 switch 别混淆**：op.cpp 里是设备级（选后端），cpu 文件里是 dtype 级（选模板）。
2. **前端负责校验，后端信任输入**：前端解析 Tensor 校验合法性，后端只拿裸指针直接算。
3. **dtype 校验 ≠ 全相同**：含索引的算子要单独校验索引张量为 i64。
4. **低精度一律 cast<float> 中间计算，算完 cast<T> 降回**。
5. **写回数值型结果时注意精度**：max_val 这类要原样保留原始 T 值。
6. **构建**：新算子按 `src/ops/<op>/cpu/<op>_cpu.cpp` 目录建文件即可，xmake 通配符 `src/ops/*/cpu/*.cpp` 自动编译，无需改构建配置。
7. **验证**：改完跑 `xmake` + `xmake install` + `cp python/llaisys/libllaisys/libllaisys.so ~/.local/lib/python3.10/site-packages/llaisys/libllaisys/`，再 `python3 test/ops/<op>.py`。
