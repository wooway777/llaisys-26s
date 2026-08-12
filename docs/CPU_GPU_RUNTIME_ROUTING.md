# 异构拷贝的 Runtime：两次 SIGSEGV 复盘

> 起因：在 DeepSeek-R1-Distill-Qwen-1.5B 的 GPU 端对端推理（`python test/test_infer.py --device nvidia`）中，权重加载 100% 后刚进入 `llaisys_infer` 即崩溃。修了两次，崩了两次，根因都和"CPU 代码碰了 GPU 指针"有关，但层次不同。
>
> 本文记录这两次段错误的定位过程与修复，并补出 `Tensor::copyFrom` / `Tensor::to` 在异构内存模型下必须遵守的不变量。文档目的不是记录改动本身（改动在 git 里），而是把"为什么这样设计"讲清楚，避免下次再加跨设备路径时重踩。

---

## 1. 两次崩溃的演进全景

```text
[python test/test_infer.py --device nvidia]
       │
       ▼
【第一次 SIGSEGV】权重加载完，进 forward 瞬间崩
   根因 A: argmaxLogits 直接 *reinterpret_cast<...>(max_idx->data())
           —— max_idx 在 GPU 显存，CPU 解引用显存指针
   根因 B: forward 用 residual->load(hidden->data())
           —— load 语义是 Host→Self，内部硬编码 H2D，
           把 hidden->data()（GPU 指针）当 Host 指针喂给 cudaMemcpy
       │
       ▼ (引入 Tensor::copyFrom / Tensor::to，forward 与 argmaxLogits 改用它们)
【第二次 SIGSEGV】gdb 顶帧 __memcpy_avx512_unaligned_erms
   根因: 初版 copyFrom 里 setDevice(this->deviceType())
         —— D2H 时 this 是 CPU 张量，切到了 CPU Runtime，
         CPU Runtime 的 memcpy_sync 是 std::memcpy，直接读 GPU 显存 → 指令级 SIGSEGV
       │
       ▼ (copyFrom 内部按 src/dst 设备智能选 Runtime)
【推理通过】
```

两次崩溃的层次差异是本文的核心：
- 第一次是 **Model 层违约**：模型代码直接碰了裸 GPU 指针。
- 第二次是 **Tensor 层违约**：拷贝原语选错了 Runtime，让 CPU 的 `memcpy` 去读显存。

---

## 2. 第一次：Model 层碰裸指针

### 2.1 现象

```text
Loading weights: 100%|...| 339/339 [00:00<00:00, 411.09it/s]
Segmentation fault (core dumped)

...

Current thread 0x00007fb8639c8080 (most recent call first):
File "/data/llaisys/python/llaisys/models/qwen2.py", line 122 in generate
File "/data/llaisys/test/test_infer.py", line 99 in llaisys_infer
File "/data/llaisys/test/test_infer.py", line 157 in <module>
```

`python -X faulthandler` 指向 `qwen2.py:122 generate` → C API `llaisysQwen2ModelInfer` → `Qwen2::infer` → `Qwen2::forward`。

### 2.2 两处根因

**(a) `argmaxLogits` 直接解引用 GPU 指针**

```cpp
auto max_idx = createTensor({1}, LLAISYS_DTYPE_I64);   // _device=nvidia → 分配在显存
ops::argmax(max_idx, max_val, vals);                   // GPU kernel 写入结果
return *reinterpret_cast<const int64_t *>(max_idx->data());  // 🔴 CPU * 显存指针
```

`max_idx->data()` 返回的是 `cudaMalloc` 出来的虚拟地址，CPU 用 `*` 解引用它，硬件级 Page Fault，立即 SIGSEGV。

**(b) `forward` 用 `load` 做 GPU→GPU 拷贝**

```cpp
residual->load(hidden->data());                                  // 🔴
_k_cache[l]->slice(0, _cur_len, _cur_len + ntoken)->load(k3->data());  // 🔴
```

`Tensor::load` 的语义是"把 Host 缓冲加载到 Self"，内部按 `deviceType()==CPU ? H2H : H2D` 选方向。GPU 模式下它无脑走 H2D，把 `hidden->data()`（显存地址）当作 Host 源指针喂给 `cudaMemcpy(dst, src, n, HostToDevice)`——CUDA 驱动按 Host 指针去读这块地址，触发非法访问。

### 2.3 为什么不改 `load` 签名

最初尝试过给 `load` 加 `srcDevice` 参数，让方向由双方设备共同决定。这个方向不对，原因有二：

1. **语义清晰性**：`load` 的契约是"从 Host 裸指针装到 Self"，权重装载、token 输入、`pos_t` 装载都依赖这个契约。一旦 `load` 能吃任意设备指针，调用方每次都要显式传 `srcDevice`，原本清晰的"装权重"语义被稀释成"通用拷贝"。
2. **接口分工**：`Tensor` 本来就预留了 `to(device)` 这个跨设备拷贝接口（之前是桩代码）。缺的不是 `load` 的方向参数，而是一个"Tensor 间拷贝"的原语。

所以最终方案：保留 `load` 单参数语义不变，新增 `copyFrom(const Tensor&)` 处理 Tensor 间拷贝，并实现 `to(device)` 复用 `copyFrom`。

---

## 3. 第二次：Tensor 层选错 Runtime

### 3.1 现象与定位

加了 `copyFrom` 后重新编译运行，依然 SIGSEGV。`gdb` 抓到：

```text
#0  __memcpy_avx512_unaligned_erms () at ../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:364
#1  0x... in ?? () from .../libllaisys.so
```

顶帧是 **CPU 的 `std::memcpy` 汇编优化实现**（AVX-512 ERMS）。

### 3.2 根因：初版 `copyFrom` 切错了 Runtime

初版实现：

```cpp
void Tensor::copyFrom(const Tensor &src) {
    ...
    core::context().setDevice(this->deviceType(), this->deviceId());  // 🔴 切到 dst
    auto api = core::context().runtime().api();
    api->memcpy_sync(this->data(), src.data(), numel()*elementSize(), kind);
}
```

`argmaxLogits` 里 `max_idx->to(LLAISYS_DEVICE_CPU)` 触发的链路：
1. `to` 在 CPU 上 `create` 一个新张量 `idx_host`，调 `idx_host->copyFrom(*max_idx)`。
2. `copyFrom` 里 `this` 是 `idx_host`（CPU），`src` 是 `max_idx`（GPU）。
3. `setDevice(this->deviceType())` → 切到 **CPU Runtime**。
4. 拿到的 `api` 是 CPU Runtime 的虚表，其 `memcpy_sync` 就是 `std::memcpy(dst, src, n)`，**完全忽略 `kind` 参数**。
5. 实际执行 `std::memcpy(cpu_buf, gpu_ptr, 8)` → CPU AVX-512 读指令去读显存虚拟地址 → SIGSEGV。

### 3.3 不变量：谁执行 memcpy

只要 src 或 dst 中**任意一个是 GPU 张量**，`memcpy_sync` 必须由 **GPU Runtime** 发起，走 `cudaMemcpy`——只有它能原生处理 H2D/D2H/D2D，并让 DMA 控制器去搬数据。CPU Runtime 的 `memcpy_sync` 只能处理 H2H，传 `D2H` 给它等于让 CPU 用通用指令去读显存。

四象限的正确选演：

| src \ dst | CPU | GPU |
|---|---|---|
| CPU | H2H，CPU Runtime 执行 | H2D，**GPU Runtime** 执行（dst 的卡）|
| GPU | D2H，**GPU Runtime** 执行（src 的卡）| D2D，**GPU Runtime** 执行（dst 的卡，跨卡时驱动走 peer）|

注意 D2H 这一格特别反直觉：**dst 在 CPU，但执行 Runtime 要切到 src（GPU）的卡**。因为 `cudaMemcpy` 是由"发起端"的 CUDA context 调度的，src 在哪张卡，就必须 `setDevice` 到那张卡再调 `cudaMemcpy`，否则要么走错 context、要么像本例一样退化成 CPU `memcpy`。

---

## 4. 最终实现

### 4.1 `Tensor::copyFrom`

```cpp
void Tensor::copyFrom(const Tensor &src) {
    ASSERT(src.dtype() == this->dtype(), "copyFrom: dtype mismatch.");
    ASSERT(src.shape() == this->shape(), "copyFrom: shape mismatch.");
    ASSERT(src.isContiguous() && this->isContiguous(),
           "copyFrom: both tensors must be contiguous (non-contiguous copy not supported yet).");

    const bool src_cpu = (src.deviceType() == LLAISYS_DEVICE_CPU);
    const bool dst_cpu = (this->deviceType() == LLAISYS_DEVICE_CPU);

    llaisysMemcpyKind_t kind;
    llaisysDeviceType_t exec_dev;
    int exec_dev_id;
    if (src_cpu && dst_cpu) {
        kind = LLAISYS_MEMCPY_H2H;
        exec_dev = LLAISYS_DEVICE_CPU; exec_dev_id = 0;
    } else if (src_cpu && !dst_cpu) {        // H2D：由 dst(GPU) Runtime 发起
        kind = LLAISYS_MEMCPY_H2D;
        exec_dev = this->deviceType(); exec_dev_id = this->deviceId();
    } else if (!src_cpu && dst_cpu) {        // D2H：由 src(GPU) Runtime 发起
        kind = LLAISYS_MEMCPY_D2H;
        exec_dev = src.deviceType(); exec_dev_id = src.deviceId();
    } else {                                  // D2D：由 dst(GPU) Runtime 发起
        kind = LLAISYS_MEMCPY_D2D;
        exec_dev = this->deviceType(); exec_dev_id = this->deviceId();
    }

    core::context().setDevice(exec_dev, exec_dev_id);
    auto api = core::context().runtime().api();
    api->memcpy_sync(this->data(), src.data(), numel()*elementSize(), kind);
}
```

几个容易漏的点：

- `src.data()` / `this->data()` 都已经把 `_offset`（字节偏移）算进去，所以 slice 产生的视图也能直接拷，不需要在 `copyFrom` 里再处理 offset。
- D2D 跨卡场景：当前选 dst 的卡作为执行 Runtime。`cudaMemcpy` 在同卡 D2D 走显存到显存，跨卡 D2D 驱动内部会走 peer-to-peer 或经 Host 中转，调用方不用关心——但前提是 `setDevice` 切到了 dst 的卡。
- H2H 走 CPU Runtime 不是"顺手"，而是刻意：CPU Runtime 的 `memcpy_sync` 就是 `std::memcpy`，对 H2H 是最高效路径；让 GPU Runtime 去做 H2H 反而要绕一层 CUDA 驱动。

### 4.2 `Tensor::to`

```cpp
tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    int dst_device = (device < 0) ? this->deviceId() : device;
    tensor_t dst = Tensor::create(this->shape(), this->dtype(), device_type, dst_device);
    dst->copyFrom(*this);
    return dst;
}
```

`device = -1` 表示"用 src 的 deviceId"。这样 `max_idx->to(LLAISYS_DEVICE_CPU)` 不用关心 max_idx 在哪张卡——CPU 设备忽略 deviceId，GPU→CPU 的 D2H 会在 `copyFrom` 里自动切到 src 的卡。

### 4.3 `Qwen2` 侧的改动

```cpp
// forward：残差保存与 KV cache 写入，全部改用 copyFrom
residual->copyFrom(*hidden);
_k_cache[l]->slice(0, _cur_len, _cur_len + ntoken)->copyFrom(*k3);
_v_cache[l]->slice(0, _cur_len, _cur_len + ntoken)->copyFrom(*v3);
// ... MLP 子块同上

// argmaxLogits：to(CPU) 把索引拉回 Host 再解引用
auto idx_host = max_idx->to(LLAISYS_DEVICE_CPU);
return *reinterpret_cast<const int64_t *>(idx_host->data());
```

`load` （权重装载、tokens/pos 装载）调用点保持原样，因为它们的 src 确实是 Host 缓冲，`load` 的 H2D 语义正好对。

---

## 5. 推理链路：数据从哪来、到哪去

前两节讲的是"为什么 copyFrom 要这样写"，这一节讲"一次推理从 Python 进来到吐 token 出去，每个张量在哪块设备上诞生、何时跨设备、走哪个接口"。把它当成一张数据生命周期地图，下次加跨设备路径时对照这张图确认 src/dst 各在哪。

### 5.1 链路全景

```text
Python (Host)                       C API (Host)                      C++ Qwen2 (device=_device)
─────────────                       ─────────────                      ─────────────────────────
qwen2.py: load_model                qwen2.cc: ModelCreate              构造期：所有权重 + KV cache
  safetensors → numpy buffer          device_id 转发                    createTensor → Tensor::create
  data_ptr() ─────────────────────►  LoadWeight(data) ────────────────► load(data) → H2D cudaMemcpy
                                                                        权重落显存（cudaMalloc 区）

qwen2.py: generate                  qwen2.cc: ModelInfer              forward：
  ids = (c_int64*n)(*inputs)          infer(token_ids, n) ───────────►  tokens/pos_t: load(H2D)
  ids ─────────────────────────────►                                    hidden = embedding(...)
                                                                        每层: copyFrom(D2D) + ops(GPU)
                                                                        _last_logits = linear(h, lm_w)
                                                                        argmax: max_idx 在 GPU
                                                                        idx_host = max_idx->to(CPU)  ← D2H
                                          return idx ─────────────────◄  *idx_host->data()  ← Host 读
  nxt = Step(...) / 循环
```

四类设备边界：
- **构造期**：权重/KV cache 在 GPU 上 `cudaMalloc` 一次，永久驻留。
- **加载期**：Python Host buffer 经 `Tensor::load` 走 H2D 灌入显存。
- **前向**：tokens/pos_t 一次 H2D；其余全程 GPU；残差与 KV cache 写入走 D2D `copyFrom`。
- **采样**：argmax 在 GPU 算出 max_idx，`to(CPU)` 走 D2H 拉回 Host，CPU 读 int64 返回 Python。

### 5.2 Python 侧：数据全留 Host，只传裸指针

`python/llaisys/models/qwen2.py`：
- `generate`（L119-130）：`ids = (c_int64 * n)(*inputs)` 在 Python 进程堆建 int64 数组，把裸指针 `ids` 传给 `llaisysQwen2ModelInfer`。
- `load_weight`（L70-74）：safetensors 读出的 numpy/torch buffer，取 `tensor.data_ptr()`（Host 指针）传给 `llaisysQwen2ModelLoadWeight`。
- `ModelCreate`（L55）：传 `device` 与 `device_id=0`，决定后续所有张量的物理位置。

Python 侧不做任何 GPU 操作，只负责"把 Host 指针交出去"。

### 5.3 C API 绑定层：零拷贝透传

`src/llaisys/models/qwen2.cc`：
- `ModelCreate`（L15-18）：`device_id = device_ids[0]`，`new LlaisysQwen2Model(meta, device, device_id)`。
- `LoadWeight`（L24-26）：`model.loadWeight(name, data)`——data 还是 Python 那个 Host 指针。
- `Infer`（L32-38）：`model.infer(token_ids, ntoken)`——token_ids 还是 Python 那个数组。

绑定层只决定 device_id 并转发，不分配、不拷贝、不碰指针内容。

### 5.4 构造期：所有权重 + KV cache 一次性落在 `_device`

`src/models/qwen2/qwen2.cpp` 构造函数（L28-69），所有张量经 `createTensor`（L266-268），最终走 `Tensor::create(shape, dtype, _device, _device_id)`：

| 张量 | 形状 | 用途 |
|---|---|---|
| `_in_embed` | [voc, hs] | 嵌入表（tied 时 lm_head 共享）|
| `_out_norm_w` | [hs] | 最终 RMSNorm γ |
| `_attn_norm_w[l]` / `_mlp_norm_w[l]` | [hs] | 每层两个 RMSNorm γ |
| `_attn_q/k/v_w[l]` | [n*dh, hs] | Q/K/V 投影 |
| `_attn_q/k/v_b[l]` | [n*dh] | Q/K/V bias |
| `_attn_o_w[l]` | [hs, nh*dh] | 输出投影 |
| `_mlp_gate/up_w[l]` | [di, hs] | MLP gate/up |
| `_mlp_down_w[l]` | [hs, di] | MLP down |
| `_k_cache[l]` / `_v_cache[l]` | [maxseq, nkvh, dh] | KV cache |

GPU 模式下 `_device=NVIDIA`，这些全部经 `Tensor::create` 走 `allocateDeviceStorage` → `cudaMalloc`，**永久驻留显存**，推理期间不再移动。

### 5.5 加载期：Host → Device 的 H2D 灌注

`Qwen2::loadWeight`（L71-144）所有分支统一 `xxx->load(data)`，`data` 是 Python Host 指针。`Tensor::load`（`src/tensor/tensor.cpp` L295-304）：

```cpp
api->memcpy_sync(this->data(), src_, numel()*elementSize(),
                 deviceType()==CPU ? H2H : H2D);
```

GPU 权重走 H2D，`cudaMemcpy(HostToDevice)` 把 Python 的 safetensors buffer 灌进显存。这是推理链路上**仅有的两次 H2D 之一**（另一次是 forward 里的 tokens/pos_t）。

### 5.6 前向：纯 GPU 张量链 + 两处 D2D

`Qwen2::forward`（L161-245），GPU 模式下所有 `createTensor` 都在显存：

```text
节点                          张量                设备    接口
─────────────────────────────────────────────────────────────────
tokens/pos_t 装载              tokens, pos_t       H→D     load (H2D)        ← 仅有的 H2D
embedding                     hidden              GPU     kernel
残差保存                      residual <- hidden  D→D     copyFrom          ← D2D #1
rms_norm/linear/rope           h, q, k, v          GPU     kernel
KV cache 写入                 _k_cache <- k3      D→D     copyFrom (slice)  ← D2D #2
                              _v_cache <- v3      D→D     copyFrom (slice)
self_attention/linear/add      attn3, o, hidden   GPU     kernel
MLP 子块                      gate/up/fused/down  GPU     kernel
                              residual <- hidden  D→D     copyFrom          ← D2D #3
最终 norm + lm_head           h, _last_logits     GPU     kernel
```

要点：
- **tokens/pos_t 是 forward 里唯一的 H2D**：`tokens->load(token_ids)`（L171）、`pos_t->load(pos.data())`（L178）。token_ids 来自 Python，pos.data() 是 forward 内构造的 `std::vector<int64_t>`（Host 栈/堆）。
- **残差保存走 D2D `copyFrom`**：`residual->copyFrom(*hidden)` 出现两次（L192 注意力子块前、L224 MLP 子块前），都是 GPU→GPU。
- **KV cache 写入走 slice + D2D `copyFrom`**：`_k_cache[l]->slice(0, _cur_len, _cur_len+ntoken)->copyFrom(*k3)`（L210-211）。slice 只改 `_offset` 不分配新 storage，`copyFrom` 内部 `this->data()` 已把 offset 算进去，直接 D2D 写到 cache 的对应位置。
- **算子内部零分配零搬运**：所有 `ops::xxx` 只接受调用方排布好的裸 device 指针，kernel 在 GPU 上跑，输出写到调用方给的 device 输出张量。`src/ops/*/op.cpp` 里没有任何 `createTensor`/`load`/`copyFrom`/`to` 调用。

### 5.7 采样：argmax 的 D2H 回拉

`Qwen2::argmaxLogits`（L244-263）：

```cpp
auto max_idx = createTensor({1}, LLAISYS_DTYPE_I64);   // GPU
ops::argmax(max_idx, max_val, vals);                  // kernel 写 max_idx (device)
auto idx_host = max_idx->to(LLAISYS_DEVICE_CPU);       // D2H
return *reinterpret_cast<const int64_t*>(idx_host->data());  // Host 读
```

`to(CPU)` → `Tensor::create(CPU)` + `copyFrom(*this)`。`copyFrom` 检测到 `src=GPU, dst=CPU`，选 `D2H` 并 `setDevice` 到 **src 的 GPU 卡**（不是 dst 的 CPU！）发起 `cudaMemcpy(DeviceToHost)`。这是推理链路上**唯一的 D2H**，把一个 int64 从显存拉到 pinned host buffer，CPU 才能安全 `*` 解引用。

### 5.8 Tensor::create 的设备选演：决定物理位置的分水岭

`src/tensor/tensor.cpp` L18-45：

```cpp
if (device_type == CPU && current_runtime != CPU) {
    storage = runtime.allocateHostStorage(...);   // 激活 runtime 是 GPU → 只分 host
                                                    // → cudaMallocHost (pinned)
} else {
    setDevice(device_type, device);
    storage = runtime.allocateDeviceStorage(...);  // GPU → cudaMalloc；CPU+激活CPU → malloc
}
```

三象限：
| 请求 device | 当前激活 runtime | 走哪 | 底层 API |
|---|---|---|---|
| GPU | 任意 | setDevice(GPU) → allocateDeviceStorage | `cudaMalloc` |
| CPU | GPU | allocateHostStorage（不切设备）| `cudaMallocHost`（pinned）|
| CPU | CPU | setDevice(CPU) → allocateDeviceStorage | `malloc` |

这个分叉解释了为什么 `max_idx->to(CPU)` 拿到的 `idx_host` 是 pinned host（当前线程激活的是 GPU runtime），而不是普通 malloc 堆——pinned host 可被 DMA 直接访问，D2H 走得更稳。

### 5.9 Storage / Runtime / Context：底层的三个选演器

- **Storage 层**（`src/core/storage/storage.cpp` L21-35）：`isHost()` 则 `deviceType()==CPU`，否则取 runtime 的设备类型。Storage 的 deviceType 就是 `copyFrom` 选方向的依据。
- **Runtime 层**（`src/core/runtime/runtime.cpp` L54-60）：`allocateDeviceStorage` → `NaiveAllocator::allocate` → `_api->malloc_device`；NVIDIA runtime 下即 `cudaMalloc`（`src/device/nvidia/nvidia_runtime_api.cu` L66-70）；CPU runtime 下即 `malloc`。`allocateHostStorage` 同理走 `cudaMallocHost` / `malloc`。
- **Context 层**（`src/core/context/context.cpp` L61-75）：`setDevice` 比较 `_current_runtime`，不一致则 `_deactivate→_activate`，`_activate` 即 `cudaSetDevice(device_id)`（runtime.cpp L29-32）。`context()` 是 `thread_local`（L86-89）。

所以 `Tensor::load` / `copyFrom` / `to` 在 memcpy 前都先 `setDevice`，保证 `cudaMemcpy` 在正确的当前 CUDA 设备上发起——这就是 §3.3 不变量"谁执行 memcpy"的底层落点。

### 5.10 一句话总结每个阶段的数据位置

| 阶段 | 数据 | 位置 | 接口 |
|---|---|---|---|
| Python 入口 | token ids / weight buffer | Host（Python 堆）| 裸指针传 C |
| C API 绑定 | 同上 | Host | 零拷贝转发 |
| 构造 | 权重 + KV cache | Device（cudaMalloc）| `Tensor::create` |
| 权重加载 | 同上 | H→D | `Tensor::load` (H2D) |
| forward tokens | tokens / pos_t | H→D | `Tensor::load` (H2D) |
| forward 计算 | hidden/q/k/v/attn/mlp | Device | kernel launch |
| 残差 / KV cache | residual / cache slice | D→D | `Tensor::copyFrom` (D2D) |
| argmax 输出 | max_idx | Device→Host | `Tensor::to(CPU)` → `copyFrom` (D2H) |
| 返回 Python | int64 token id | Host | C 返回值 |

**仅有的三次跨设备拷贝**：权重 H2D（加载期）、tokens/pos_t H2D（每步 forward）、argmax D2H（每步采样）。其余全是 GPU 内 D2D 或 kernel 计算。

---

## 6. 调试 SOP

```text
[SIGSEGV / 崩溃]
   │
   1. python -X faulthandler script.py
      → 定位崩在哪个 Python 函数 / C API 入口
   │
   2. gdb --args python script.py; r; bt
      → 看 Frame #0：
         - __memcpy_avx512 / mov 指令 → CPU 直接读了 GPU 显存
           （Runtime 选错，或 Model 层碰了裸 GPU 指针）
         - 动态库内部 ?? → 检查 .so 未定义符号 / RDC 链接
   │
   3. compute-sanitizer python script.py
      → 查 CUDA kernel 越界、非法地址、API 返回错误码
```

对照 §5 的数据流转图，崩溃点能快速归位到某一类节点：
- 崩在 H2D 节点（权重/tokens 装载）→ 检查 `load` 的 src 是否真是 Host 指针。
- 崩在 D2D 节点（残差/KV cache）→ 检查 `copyFrom` 的 Runtime 是否落回 CPU `memcpy`。
- 崩在 D2H 节点（argmax 回拉）→ 检查 `to(CPU)` 是否切到了 src 的 GPU 卡发起 `cudaMemcpy`。
- 崩在 kernel launch → 用 `compute-sanitizer` 看是不是某个算子收到了错设备的指针。
