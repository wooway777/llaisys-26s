# 作业 #1：张量（Tensor）实现笔记

## 1. 作业概览

张量（Tensor）是多维数据的表示，是 LLAISYS 以及大多数 AI 框架（如 PyTorch）的基本构建单元。本作业要求实现 `src/tensor/tensor.hpp` 中声明的五个函数，让一个 `Tensor` 具备加载数据、判断连续、重塑视图、维度置换、切片等能力。

| 任务 | 函数 | 说明 |
|------|------|------|
| 1.1 | `load(const void *src)` | 将主机（CPU）数据加载到张量（可能位于设备上） |
| 1.2 | `isContiguous() const` | 判断张量在内存中是否连续 |
| 1.3 | `view(const std::vector<size_t> &shape)` | 不搬移数据地重塑形状 |
| 1.4 | `permute(const std::vector<size_t> &order)` | 不搬移数据地重排维度顺序 |
| 1.5 | `slice(dim, start, end)` | 沿某维度切片，`[start, end)` |
| 1.6 | `python test/test_tensor.py` | 运行测试 |

> 本实现还顺手完成了头文件里标注为 "Challenging features" 的 `contiguous()`、`reshape()`、`to()` 三个函数，详见 [第 6 节](#6-挑战性功能contiguous-reshape-to)。

## 2. 背景：Tensor 的数据结构与内存模型

`Tensor` 对象由三部分组成（[src/tensor/tensor.hpp](../src/tensor/tensor.hpp)）：

- **`_storage`**（`core::storage_t`）：指向存储张量数据内存块的**共享指针**。多个张量可以共享同一块存储（例如 `view`、`slice`、`permute` 得到的都是原张量的视图，共享底层数据）。
- **`_offset`**：张量在存储中的起始索引，单位为**字节**。
- **`_meta`**：元数据，包含 `dtype`（数据类型）、`shape`（形状）、`strides`（步长）。

### 2.1 stride（步长）的含义

步长描述的是"沿某维度前进一步，在内存中跨越多少个**元素**"。对于形状 `(3, 4, 5)` 的**行主序**（row-major）连续张量，步长为 `(20, 5, 1)`，即：

```
stride[dim] = prod(shape[dim+1:])     # 其右侧所有维度大小的乘积
```

元素在内存中的位置为：

```
byte_offset = _offset + sum(i[dim] * strides[dim]) * elementSize
```

### 2.2 张量的内存归属

- 内存由 `Runtime`（设备资源管理器）通过 `allocateDeviceStorage` / `allocateHostStorage` 分配，见 [src/core/runtime/runtime.hpp](../src/core/runtime/runtime.hpp)。
- CPU 版 `memcpy_sync` 就是 `std::memcpy`（[cpu_runtime_api.cpp](../src/device/cpu/cpu_runtime_api.cpp)），`kind`（H2H / H2D / D2H / D2D）在 CPU 上不做区分；但代码按标准 API 写，切换到 CUDA 设备时无需改动。

## 3. 构建与测试

```bash
# 构建 C++ 后端
xmake
xmake install
pip install ./python/

# 运行张量测试（本项目 Python 在 .venv 中）
.venv/bin/python test/test_tensor.py
```

`test_tensor.py` 用 `torch.arange(60).reshape(3, 4, 5)` 构造参考张量，将数据 `load` 进 LLAISYS 张量后，依次验证 `view / permute / slice`，每一步都与 PyTorch 对比 **shape、strides、is_contiguous 和数据内容**（通过 `check_equal`）。

## 4. 任务逐项实现

### 4.1 任务 1.1：`load(const void *src)`

把主机内存的数据拷贝进张量，张量可能位于设备上。实现要点：

```cpp
void Tensor::load(const void *src_) {
    // 1. 先切到张量所在的设备上下文（runtime API 的入口在 context 里）
    core::context().setDevice(this->deviceType(), this->deviceId());
    // 2. 按张量所在设备选择 memcpy 的方向
    llaisysMemcpyKind_t kind = (this->deviceType() == LLAISYS_DEVICE_CPU)
                                   ? LLAISYS_MEMCPY_H2H
                                   : LLAISYS_MEMCPY_H2D;
    // 3. 通过 runtime API 做同步拷贝
    core::context().runtime().api()->memcpy_sync(
        this->data(), src_, this->numel() * this->elementSize(), kind);
}
```

**关键点：**

- 从构造函数可知，获取"当前设备上下文"的方式是 `core::context().runtime()`；每个线程一个 `Context`，用 `setDevice` 切换当前激活设备。
- `data()` 返回 `_storage->memory() + _offset`，即带偏移的起始地址。
- 拷贝字节数 = `numel() * elementSize()`。

### 4.2 任务 1.2：`isContiguous()`

从最内层维度（最后一个维度）向前扫描：若维度大小为 1，则不影响连续性，跳过；否则要求其步长恰好等于"右侧所有非 1 维度大小的乘积"。

```cpp
bool Tensor::isContiguous() const {
    size_t expected = 1;
    for (int64_t i = (int64_t)_meta.shape.size() - 1; i >= 0; i--) {
        if (_meta.shape[i] == 1) continue;              // size-1 维不影响连续性
        if (_meta.strides[i] != (ptrdiff_t)expected) return false;
        expected *= _meta.shape[i];
    }
    return true;
}
```

**关键点：**

- 跳过 `size == 1` 的维度与 PyTorch 一致：`(1, 3, 5)` 即使步长是 `(15, 5, 1)` 也被视为连续。
- 这与 `view` 的兼容性判断相互配合：view 算法里同样先"折叠 size-1 维"。

### 4.3 任务 1.3：`view(const std::vector<size_t> &shape)` ⭐

作业特别提醒：

> 这个函数不是简单地改变张量的形状那么简单。如果新视图与原始张量不兼容，它应该引发错误。想想一个形状为 `(2, 3, 5)`、步长为 `(30, 10, 1)` 的张量。你还能在不传输数据的情况下将其重塑为 `(2, 15)` 吗？

答案是**不能**。这里 `(3, 5)` 并不是连续的一段：最内层只有最后一维 `5`（stride 1）是连续 run，而第 1 维步长是 `10`，不是 `5×1=5`，说明三行在内存中被空洞隔开（物理下标 `0-4`、`10-14`、`20-24`），无法无拷贝地合并成 `15`。

实现分两步：

1. `numel` 必须相等：`prod(shape) == prod(old_shape)`，否则报错。
2. 调用 `computeViewStrides` 计算新步长；不兼容则 `ASSERT` 报错（提示先 `contiguous()`）。

`computeViewStrides` 是对 PyTorch `TensorImpl::computeStride_impl` 中 view 逻辑的移植，采用 **run 合并/拆分** 的思路：

```cpp
static bool computeViewStrides(old_shape, old_strides, new_shape, out_strides) {
    // —— 边界：numel == 0 ——
    // 零元素张量可视图为任意 numel 同为 0 的形状：形状相同则保留原步长，
    // 否则合成 resize 风格的步长（最右为 1，其余 = max(next,1) * next_stride）。

    // —— 预处理：折叠源张量中 size-1 的维度 ——
    // 它们不占据长度，也不影响视图是否可行。

    // —— 主循环：从最内层向最外层，逐维分配新步长 ——
    // old_size / inner_stride 描述"当前 run"（一段连续、可合并的旧维组）；
    // extent 记录当前新维度已消耗的扁平元素个数。
    for (ni = new_shape.size() - 1; ni >= 0; ni--) {
        out_strides[ni] = cur_stride;
        extent *= new_shape[ni];
        // 当新维度跨越当前 run 之外时，尝试合并下一个旧维度：
        //   前提是旧维步长首尾相接（ost[oi-1] == ost[oi] * os[oi]）
        while (extent > old_size) { if (!衔接) return false; 合并旧维; }
        // extent == old_size：run 耗尽，开始新 run
        // extent <  old_size：拆分当前 run，cur_stride = inner_stride * extent
    }
    // 若旧维还没耗尽，说明 numel 不匹配，返回 false。
}
```

**关键点（算法意图）：**

- **连续性判定**：新旧两段维度能否合并，取决于旧维步长是否"首尾相接"，即 `strides[i-1] == strides[i] * shape[i]`。这保证了合并后新维度在内存中仍是连续推进的。
- **run 的概念**：一组可以整体被合并/拆分的连续旧维度。新维度可以等于 run 的大小（完整消耗）、小于 run 大小（拆分，用 `inner_stride * extent` 作为新步长）、大于 run 大小（先合并更多旧维）。
- **零元素与 size-1 维**是两类容易漏掉的边界，处理不好会让合法的 `view` 被误拒绝。

> 例：`(2, 3, 5)` 步长 `(30, 10, 1)` → `view(2, 15)`：
> 最内层 run 只有 `5`（stride 1）；合并成 `15` 需要 `strides[1] == strides[2] × shape[2]`，即 `10 == 1×5`，不成立 → `computeViewStrides` 返回 `false`，**view 失败**。
>
> 对照：若步长是 `(15, 5, 1)`（连续），`(3, 5)` 恰好是连续 15 个元素，`view(2, 15)` 成功，新步长 `(15, 1)`。

### 4.4 任务 1.4：`permute(const std::vector<size_t> &order)`

验证 `order` 是长度为 `ndim` 的排列后，把 `shape` 和 `strides` 按 `order` 重新排序；**共享原 storage 和 offset，不搬移任何数据**。

```cpp
tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == this->ndim(), "...");
    // 校验 order 是合法排列（维度越界、重复元素）
    std::vector<size_t>     new_shape;
    std::vector<ptrdiff_t>  new_strides;
    for (size_t i = 0; i < this->ndim(); i++) {
        new_shape[i]   = _meta.shape[order[i]];
        new_strides[i] = _meta.strides[order[i]];
    }
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}
```

**关键点：**

- `shape` 与 `strides` 要**同步**置换，否则语义错误。
- 置换后张量几乎必然不再连续（除非 `order` 是恒等排列），`isContiguous()` 会正确返回 `false`。
- 转置是 `permute` 的特例：`t.permute(1, 0)`。

### 4.5 任务 1.5：`slice(size_t dim, size_t start, size_t end)`

沿第 `dim` 维切片 `[start, end)`。切片是视图操作：**形状变小、步长不变、存储共享、偏移前移**。

```cpp
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < this->ndim(), "...");
    CHECK_ARGUMENT(start <= end && end <= _meta.shape[dim], "...");

    std::vector<size_t> new_shape = _meta.shape;
    new_shape[dim] = end - start;                       // 只改目标维长度
    size_t new_offset = _offset + start * _meta.strides[dim] * this->elementSize();
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, new_offset));
}
```

**关键点：**

- 只有被切的那一维长度变化，其余维不变；**strides 原样保留**。
- 偏移按 **字节** 计算：`start` 个元素 × 步长 × `elementSize()`。
- 切片不会让连续张量变不连续（切出来仍是连续的一段），但"切片之后再 permute"就会产生不连续视图。

### 4.6 任务 1.6：测试结果

`python test/test_tensor.py` 输出（节选）：

```
===Test load===
===Test view===
===Test permute===
===Test slice===
Test passed!
```

其中 `permute(2,0,1)` 的调试输出 `shape[5 3 4] strides[1 20 5]`，数据按新步长正确重排，验证了零拷贝视图的语义。

## 5. 测试框架如何验证视图

`check_equal`（[test_utils.py](../test/test_utils.py)）是值得注意的：它用 `torch.as_strided` 在零张量上构造与 LLAISYS 张量**完全相同的 shape/strides**，然后只做一次 `memcpy` 从 LLAISYS 数据指针拷入，从而比较"步长描述的内存布局"是否一致。这说明：

- 测试关心的是**步长与数据指针配合后的逻辑视图**，而不是物理内存顺序；
- 实现只要保证 `shape / strides / offset` 三者自洽，就能通过。

## 6. 挑战性功能：`contiguous` / `reshape` / `to`

这三者不在作业的必选范围内，但 `view` 的不兼容错误提示会引导用户调用 `contiguous()`，因此一并实现。

### 6.1 `contiguous()`

把非连续张量拷贝成连续张量：

- 若已连续，直接返回共享同一 storage 的视图；
- 否则新建一块设备/主机存储，**按行主序逐元素**把源数据按步长寻址拷贝过去。

```cpp
for (flat = 0; flat < n; flat++) {
    src_off = sum(idx[d] * strides[d]);
    api->memcpy_sync(dst + flat*elem, src + src_off*elem, elem, kind);
    // 行主序递增 idx（最内层先溢出）
}
```

CPU 上可用 `std::memcpy` 一次一个元素；元素个数不大时可行，后续可作为优化点（逐行 memcpy / 向量化）。

### 6.2 `reshape(shape)`

先尝试无拷贝的 `view`（走同一个 `computeViewStrides`）；不兼容则**回退为 `contiguous()` + `view`**。这正是 PyTorch `reshape` 的语义：能 view 就 view，不能就拷贝。

### 6.3 `to(device_type, device)`

设备间搬移：

- 同设备直接返回自身；
- 设备→设备（如 NVIDIA→NVIDIA）经由**主机内存中转**（`to(cpu)` 再 `to(target)`）；
- 否则先 `contiguous()` 确保按连续内存一次 `memcpy_sync`，方向按两端设备组合选 H2D / D2H / D2D。

## 7. 心得与踩坑

1. **偏移是字节，步长是元素**：`slice` 里最容易犯的错就是忘记 `* elementSize()`。`data()` 返回 `storage->memory() + _offset`，`_offset` 直接按字节索引，因此所有对 `_offset` 的加减都要乘上元素大小。

2. **`view` 不是"改个 shape"**：必须验证新 shape 与原 strides 兼容。把 PyTorch 的 run 合并算法完整移植后，`(2,3,5)@(30,10,1)` 这类"部分连续"的视图才能正确处理，同时也正确拒绝真正的非法视图。

3. **size-1 维和零元素张量是隐藏的边界**：`isContiguous` 跳过 size-1 维是对的；`view` 如果不单独处理 `numel == 0`，合并循环会把 `old_size` 坍缩成 0 而误拒绝所有零元素视图。

4. **视图全家桶共享 storage**：`view / permute / slice` 都不分配新内存，返回的新 `Tensor` 只是换了 `_meta` 和 `_offset`。这也意味着**对视图写入会改到原张量**，与 PyTorch 语义一致。

5. **测试环境**：本仓库 shell 里 `python` 不在 PATH，需用 `.venv/bin/python` 运行测试。
