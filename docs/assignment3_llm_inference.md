# 作业 #3：大语言模型推理（Qwen2）实现笔记

## 1. 作业概览

本作业要在 LLAISYS 后端用 **C/C++** 实现一个真正的因果语言模型 —— [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)（`Qwen2ForCausalLM`，Qwen2.5 架构），让 Python 包装 `python/llaisys/models/qwen2.py` 用 **argmax** 采样生成与 PyTorch **逐 token 完全一致**的文本。要求：

- 推理逻辑（前向计算）全部在 LLAISYS 后端，**Python 侧禁止用 PyTorch 等框架做推理**；Python 只负责解析模型目录、把 safetensors 权重喂给后端、驱动生成循环。
- 在 `include/llaisys/models/qwen2.h` 提供模型创建 / 销毁 / 权重句柄 / 推理的 C API，在 `src/llaisys/models/` 实现 C API，像 `src/ops/` 那样在 `src/models/qwen2/` 组织 C++ 实现。
- **必须实现 KV-Cache**，否则逐 token 解码会重复重算所有前缀，慢得不可接受。
- 用 `python test/test_infer.py --model <path> --test` 验证（`--test` 把采样参数固定为 top_k=1，即 argmax）。

关键约束：`test_infer.py` 用 `assert llaisys_tokens == tokens` 做**完全相等**断言，所以我的算子数值精度必须与 PyTorch 对齐到"argmax 结果逐 token 相同"的程度。作业 #2 的算子（float32 累积、`rope` 在 float32 下用 `cosf/sinf`）正是为此设计的。

## 2. 背景：模型的架构与权重布局

### 2.1 超参数（来自 `config.json`）

| 字段 | 值 | 说明 |
|------|-----|------|
| `model_type` | `qwen2` | Qwen2.5 架构 |
| `hidden_size` (`hs`) | 1536 | 隐藏维度 |
| `num_hidden_layers` (`nlayer`) | 28 | 层数 |
| `num_attention_heads` (`nh`) | 12 | 注意力头数 |
| `num_key_value_heads` (`nkvh`) | 2 | GQA 的 KV 头数 |
| `head_dim` (`dh`) | 128 | `hs / nh` |
| `intermediate_size` (`di`) | 8960 | MLP 中间维度 |
| `vocab_size` (`voc`) | 151936 | 词表大小 |
| `rms_norm_eps` (`epsilon`) | 1e-6 | RMSNorm eps |
| `rope_theta` (`theta`) | 10000 | RoPE 底数 |
| `max_position_embeddings` (`maxseq`) | 131072 | 最大序列长度 |
| `tie_word_embeddings` | false | **lm_head 与 embedding 不共享** |
| `torch_dtype` | bfloat16 | 全模型 bf16 |

`dh` 由 `hs / nh` 推导（1536/12=128），注意 **GQA**：`nkvh=2`，每个 KV 头要被 `nh/nkvh=6` 个 Q 头共享。

### 2.2 safetensors 权重清单（339 个张量）

```
model.embed_tokens.weight                      [voc, hs]        in_embed
lm_head.weight                                 [voc, hs]        out_embed
model.norm.weight                              [hs]             out_norm_w
model.layers.{l}.input_layernorm.weight        [hs]             attn_norm_w[l]
model.layers.{l}.self_attn.q_proj.weight       [hs,  hs]        attn_q_w[l]    + bias [hs]
model.layers.{l}.self_attn.k_proj.weight       [kv,  hs]        attn_k_w[l]    + bias [kv]
model.layers.{l}.self_attn.v_proj.weight       [kv,  hs]        attn_v_w[l]    + bias [kv]
model.layers.{l}.self_attn.o_proj.weight       [hs,  hs]        attn_o_w[l]
model.layers.{l}.post_attention_layernorm.weight [hs]           mlp_norm_w[l]
model.layers.{l}.mlp.gate_proj.weight          [di,  hs]        mlp_gate_w[l]
model.layers.{l}.mlp.up_proj.weight            [di,  hs]        mlp_up_w[l]
model.layers.{l}.mlp.down_proj.weight          [hs,  di]        mlp_down_w[l]
```

（`kv = nkvh * dh = 256`。）注意 Qwen2 的 **q/k/v 投影都带 bias**，与 `LlaisysQwen2Weights` 结构体的 `attn_q_b / attn_k_b / attn_v_b` 对应。

### 2.3 单层前向

```
h_norm  = RMSNorm(h, input_layernorm.weight, eps)
q = Linear(h_norm, q_proj);  k = Linear(h_norm, k_proj);  v = Linear(h_norm, v_proj)
q = RoPE(q, theta, pos);     k = RoPE(k, theta, pos)          # 绝对位置
attn  = SelfAttention(q, k, v, scale=1/sqrt(dh))              # GQA + 因果
h    += Linear(attn, o_proj)                                   # 残差
h2    = RMSNorm(h, post_attention_layernorm.weight, eps)
glu   = SwiGLU(Linear(h2, gate_proj), Linear(h2, up_proj))     # gate=up=8960
h    += Linear(glu, down_proj)                                 # 残差
# 最后一层后：
h  = RMSNorm(h, model.norm.weight, eps)
logits = Linear(h_last, lm_head.weight)                        # [1, voc]
```

## 3. 整体设计：从 C API 到 C++ 模型

### 3.1 文件组织

```
include/llaisys/models/qwen2.h     # C API（本作业补充了 Reset 接口）
src/models/qwen2/
├── qwen2.hpp                      # class Qwen2Model 声明
└── qwen2.cpp                      # 前向推理 + KV-Cache 管理
src/llaisys/models/qwen2.cc        # C API → C++ 模型的不透明指针桥接
python/llaisys/libllaisys/qwen2.py # ctypes 绑定（Meta/Weights 结构体 + 5 个函数）
python/llaisys/models/qwen2.py     # 高层包装：解析配置、喂权重、generate 循环
```

模型对象用**不透明指针**（`struct LlaisysQwen2Model` 在 `.cc` 里定义、公共头里只前向声明），符合既有 `llaisysTensor_t` 的封装风格：

```cpp
// src/llaisys/models/qwen2.cc
struct LlaisysQwen2Model { llaisys::models::Qwen2Model *impl; };

llaisysQwen2ModelCreate(...) {
    return new LlaisysQwen2Model{new Qwen2Model(*meta, device, device_id)};
}
```

### 3.2 权重所有权：模型持有句柄，Python 填数据

`Qwen2Model` 构造时把所有权重张量按 meta 里的形状创建好，并把**句柄**放进 `LlaisysQwen2Weights` 结构体返回给 Python（`llaisysQwen2ModelWeights`）。Python 拿到每个句柄后用 `tensorLoad(handle, ptr)` 把 safetensors 的 bf16 原始字节拷进去。这样：

- 所有权单一（模型析构统一释放，Python 不持有真实所有权）；
- 计算侧通过句柄下的 `llaisys::tensor_t` 直接读同一块内存，无需二次拷贝。

```cpp
// src/models/qwen2/qwen2.cpp —— 每类权重一个数组
_w->attn_q_w[l] = _make_tensor({meta.hs, meta.hs});
_w->attn_k_w[l] = _make_tensor({meta.nkvh * meta.dh, meta.hs});
...
llaisysTensor_t Qwen2Model::_make_tensor(const std::vector<size_t> &shape) {
    return new LlaisysTensor{llaisys::Tensor::create(shape, _meta.dtype, _device, _device_id)};
}
```

Python 侧把 `model.layers.{l}.xxx` 的名字后缀映射到对应的**层数组**，按层号取句柄：

```python
layer_handles = {
    "self_attn.q_proj.weight": weights.attn_q_w,   # POINTER(c_void_p)
    ...
}
handle = layer_handles[suffix][layer]
LIB_LLAISYS.tensorLoad(handle, arr.ctypes.data)    # arr 是 bf16 numpy 数组
```

一个坑：safetensors 的 numpy 后端不会自己导入 `ml_dtypes`，加载 bf16 权重时会报 `TypeError: data type 'bfloat16' not understood`。必须在 `qwen2.py` 顶部显式 `import ml_dtypes` 注册 bf16 dtype。

### 3.3 `generate` 的 KV-Cache 语义

C API 的 `llaisysQwen2ModelInfer(model, token_ids, ntoken)` 语义：**处理这些 token（prefill 时 ntoken>1，decode 时 ntoken==1），把它们的 k/v 追加进内部 KV-Cache，返回最后一位置 logits 的 argmax**。Python 的 `generate` 于是变成：

```python
llaisysQwen2ModelReset(model)                     # 清空 KV-Cache
next = llaisysQwen2ModelInfer(model, prompt, L)   # 一次性 prefill，只算一遍
tokens = list(prompt) + [next]
while 新 token 数 < max_new_tokens and next != eos:
    next = llaisysQwen2ModelInfer(model, [next], 1)   # 逐 token decode
    tokens.append(next)
```

关键点：**prefill 只处理一次 prompt，之后每步只喂 1 个新 token**。如果每步都重喂整条前缀，KV-Cache 就形同虚设了。

## 4. 前向推理实现（`Qwen2Model::infer`）

### 4.1 主流程

```cpp
int64_t Qwen2Model::infer(const int64_t *token_ids, size_t ntoken) {
    core::context().setDevice(_device, _device_id);
    _ensure_kv_cap(_kvlen + ntoken);          // 需要时扩容 KV-Cache
    size_t qlen = ntoken;

    // 1) token embedding：i64 index [qlen] -> h [qlen, hs]
    auto idx = Tensor::create({qlen}, LLAISYS_DTYPE_I64, _device, _device_id);
    idx->load(token_ids);
    auto h = Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
    ops::embedding(h, idx, _w->in_embed->tensor);

    // 2) 28 层 transformer（见 4.2）
    for (size_t l = 0; l < _meta.nlayer; l++) { ... }

    // 3) 只对最后位置算 lm_head：h_last [1, hs] -> logits [1, voc]
    auto h_last = h->slice(0, qlen - 1, qlen);
    auto h_last_norm = Tensor::create({1, _meta.hs}, ...);
    ops::rms_norm(h_last_norm, h_last, _w->out_norm_w->tensor, _meta.epsilon);
    auto logits = Tensor::create({1, _meta.voc}, ...);
    ops::linear(logits, h_last_norm, _w->out_embed->tensor, nullptr);

    // 4) argmax 取下一个 token
    auto max_idx = Tensor::create({1}, LLAISYS_DTYPE_I64, ...);
    ops::argmax(max_idx, max_val, logits);
    int64_t next = reinterpret_cast<const int64_t *>(max_idx->data())[0];

    _kvlen += qlen;
    return next;
}
```

**优化**：lm_head 的 `[qlen, voc]` 是整条前向里最大的矩阵乘（`voc=151936`），而且生成阶段只需要最后一位置的 logits。所以只 `slice` 出最后一行 `[1, hs]` 去做，避免对整条 prompt 算一遍 `[qlen, voc]`。

### 4.2 单层展开

```cpp
for (size_t l = 0; l < _meta.nlayer; l++) {
    // RMSNorm -> 三个投影
    auto h_norm = Tensor::create({qlen, _meta.hs}, ...);
    ops::rms_norm(h_norm, h, _w->attn_norm_w[l]->tensor, _meta.epsilon);
    auto q2 = Tensor::create({qlen, _meta.hs}, ...);
    auto k2 = Tensor::create({qlen, _meta.nkvh * _meta.dh}, ...);
    auto v2 = Tensor::create({qlen, _meta.nkvh * _meta.dh}, ...);
    ops::linear(q2, h_norm, _w->attn_q_w[l]->tensor, _w->attn_q_b[l]->tensor);
    ops::linear(k2, h_norm, _w->attn_k_w[l]->tensor, _w->attn_k_b[l]->tensor);
    ops::linear(v2, h_norm, _w->attn_v_w[l]->tensor, _w->attn_v_b[l]->tensor);

    // 2D [qlen, hs/kv] -> 3D [qlen, nh/nkvh, dh]（同一块内存的 view）
    auto q = q2->view({qlen, _meta.nh, _meta.dh});
    auto k = k2->view({qlen, _meta.nkvh, _meta.dh});
    auto v = v2->view({qlen, _meta.nkvh, _meta.dh});

    // 绝对位置 [kvlen, kvlen+qlen) 的 RoPE
    auto pos = Tensor::create({qlen}, LLAISYS_DTYPE_I64, ...);
    int64_t *pp = reinterpret_cast<int64_t *>(pos->data());
    for (size_t i = 0; i < qlen; i++) pp[i] = static_cast<int64_t>(_kvlen + i);
    auto q_rot = Tensor::create({qlen, _meta.nh, _meta.dh}, ...);
    auto k_rot = Tensor::create({qlen, _meta.nkvh, _meta.dh}, ...);
    ops::rope(q_rot, q, pos, _meta.theta);
    ops::rope(k_rot, k, pos, _meta.theta);

    // 写入 KV-Cache，再对整段前缀做因果自注意力（见第 5 节）
    ...
    ops::self_attention(attn_val, q_rot, k_full->tensor, v_full->tensor, _scale);

    // 输出投影 + 残差
    auto attn_out = Tensor::create({qlen, _meta.hs}, ...);
    ops::linear(attn_out, attn_val->view({qlen, _meta.hs}), _w->attn_o_w[l]->tensor, nullptr);
    ops::add(h, h, attn_out);

    // MLP：RMSNorm -> gate/up -> SwiGLU -> down -> 残差
    ...
    ops::rms_norm(h_norm2, h, _w->mlp_norm_w[l]->tensor, _meta.epsilon);
    ops::linear(gate, h_norm2, _w->mlp_gate_w[l]->tensor, nullptr);
    ops::linear(up,   h_norm2, _w->mlp_up_w[l]->tensor,   nullptr);
    ops::swiglu(glu, gate, up);
    ops::linear(mlp_out, glu, _w->mlp_down_w[l]->tensor, nullptr);
    ops::add(h, h, mlp_out);
}
```

这里大量用到 `Tensor::view` 做「2D 线性输出 ↔ 3D 注意力输入」的**零拷贝重塑**（`hs = nh*dh`、`nkvh*dh` 保证 view 兼容）。工作张量（`h_norm`、`q2`、`gate` 等）每次调用按 `qlen` 现建，prefill 后 decode 阶段 `qlen=1`，每个都是极小分配，开销可忽略。

## 5. KV-Cache 实现

### 5.1 为什么必须要

无 KV-Cache 时，第 `t` 步 decode 要重新对**全部** `t` 个位置重算 attention 的 k/v（`qlen=t`），总复杂度 $O(T^3)$。有 KV-Cache 后，每步只算新 token 的 k/v（`qlen=1`），attention 用 `kvlen` 个缓存 key/value，总复杂度降到 $O(T^2)$（注意力部分）。

### 5.2 数据结构：可增长的连续缓存

每层两个缓存张量 `[kvcap, nkvh, dh]`，容量 `_kvcap` 从 256 开始按需翻倍（上限 `maxseq`）。之所以能直接用 `slice` 视图喂给 `self_attention`，靠的是 **对第 0 维的 slice 保持连续性**（stride 不变，`isContiguous()` 成立）：

```cpp
void Qwen2Model::_ensure_kv_cap(size_t needed) {
    if (needed <= _kvcap) return;
    size_t new_cap = (_kvcap == 0) ? 256 : _kvcap;
    while (new_cap < needed) new_cap <<= 1;
    if (new_cap > _meta.maxseq) new_cap = _meta.maxseq;
    for (size_t l = 0; l < _meta.nlayer; l++) {
        auto new_k = _make_tensor({new_cap, _meta.nkvh, _meta.dh});
        auto new_v = _make_tensor({new_cap, _meta.nkvh, _meta.dh});
        if (_kvcap > 0) {   // 把已用的 [0, _kvlen) 拷过去
            auto old_slice = new LlaisysTensor{_k_cache[l]->tensor->slice(0, 0, _kvlen)};
            auto new_slice = new LlaisysTensor{new_k->tensor->slice(0, 0, _kvlen)};
            _copy(new_slice, old_slice); ...
        }
        delete _k_cache[l]; _k_cache[l] = new_k; ...
    }
    _kvcap = new_cap;
}
```

### 5.3 写入新 key/value

新 k/v 是独立的 `[qlen, nkvh, dh]` 张量。把缓存按当前长度开一个 `[qlen, nkvh, dh]` 的 slot 视图，然后用运行时 API 拷过去（CPU 上是 `H2H` 的 `memcpy`，统一走 `LlaisysRuntimeAPI`，为作业 #4 的 CUDA 设备保留正确的分发点）：

```cpp
auto k_slot = new LlaisysTensor{_k_cache[l]->tensor->slice(0, _kvlen, _kvlen + qlen)};
auto k_wrap = new LlaisysTensor{k_rot};
_copy(k_slot, k_wrap);        // runtime()->api()->memcpy_sync(dst, src, bytes, kind)
```

### 5.4 用缓存做注意力

`self_attention` 的因果掩码规则是「query `i` 可见的最后一个 key = `i + (kvlen - qlen)`」，两条路径天然对齐：

- **prefill**：`qlen=kvlen=L`，query `i` 只可见 `0..i` —— 标准因果；
- **decode**：`qlen=1`、`kvlen=已缓存全部`，query 0 可见 `0..kvlen-1` —— 看到全部前缀。

所以直接把**整段缓存前缀** `slice(0, 0, kvlen+qlen)` 作为 k/v 传给算子即可，无需任何 mask 分支：

```cpp
size_t kvlen = _kvlen + qlen;
auto k_full = new LlaisysTensor{_k_cache[l]->tensor->slice(0, 0, kvlen)};
auto v_full = new LlaisysTensor{_v_cache[l]->tensor->slice(0, 0, kvlen)};
ops::self_attention(attn_val, q_rot, k_full->tensor, v_full->tensor, _scale);
```

## 6. Python 侧：ctypes 绑定与生成循环

### 6.1 `libllaisys/qwen2.py`

用 `ctypes.Structure` 复刻 C 结构体，注意 `size_t → c_size_t`、`int64_t → c_int64`、张量句柄数组 → `POINTER(c_void_p)`（`c_void_p` 即 `llaisysTensor_t`）：

```python
class LlaisysQwen2Meta(Structure):
    _fields_ = [("dtype", llaisysDataType_t), ("nlayer", c_size_t), ..., ("end_token", c_int64)]

class LlaisysQwen2Weights(Structure):
    _fields_ = [("in_embed", llaisysTensor_t), ..., ("attn_norm_w", POINTER(llaisysTensor_t)), ...]

lib.llaisysQwen2ModelInfer.argtypes = [llaisysQwen2Model_t, POINTER(c_int64), c_size_t]
lib.llaisysQwen2ModelInfer.restype = c_int64
```

### 6.2 权重加载

`safetensors.safe_open(..., framework="numpy")` 按需 mmap，`get_tensor` 返回 bf16 numpy 数组（`ml_dtypes.bfloat16`，2 字节/元素），`np.ascontiguousarray` 保证连续后，`arr.ctypes.data` 就是原始指针，`tensorLoad` 按张量 `numel × 2` 字节整段拷入后端。逐张量加载、用完即丢，峰值内存只占一个张量。

### 6.3 `generate` 停止条件

要与 HF `generate` 行为一致：**到达 eos 或生成满 `max_new_tokens` 就停，且 eos 本身要出现在输出里**（HF 会把 eos token 放进 `outputs[0]`）。`test_infer.py` 的断言正是 `llaisys_tokens == tokens` 的**整条序列**（含 prompt、含 eos），所以 decode 循环在 `next_token == end_token` 时 `break`，但 eos 已 append 进 `tokens`。

## 7. 数值一致性验证

`--test` 模式（argmax）要求与 PyTorch 逐 token 相同。实测（"Who are you?"，DeepSeek-R1-Distill-Qwen-1.5B，CPU）：

```
Tokens:  完全一致（16 个 prompt token + 直到 eos 的全部生成 token）
Test passed!
```

能做到一致的关键：**权重是同一份 bf16 字节**；每个算子在 float32 内累积再截断回 bf16，与 PyTorch CPU 的 bf16 行为在同一精度档；`rope` 严格按 PyTorch 参考在 float32 下计算（见作业 #2 笔记）。由于是 argmax，只要 logits 相对次序一致即逐 token 相同。

## 8. 性能

首版未开 OpenMP 时单步 decode 约 5s/token（瓶颈是 naive 单线程的 MLP 与 lm_head 大矩阵乘）。给 `llaisys-ops-cpu` 编译目标加 `-fopenmp`（`linear_cpu.cpp` 的 `#pragma omp parallel for collapse(2)` 生效），并在共享库链接加 `-fopenmp`（**注意**：`add_ldflags` 对 shared target 不生效，要用 `add_shflags`），32 核下提速约 13×，约 0.39s/token：

```lua
-- xmake/cpu.lua
if not is_plat("windows") then
    add_cxflags("-fPIC", "-Wno-unknown-pragmas", "-fopenmp")
end
-- xmake.lua（llaisys target）
if not is_plat("windows") then
    add_shflags("-fopenmp")   -- 链接 libgomp，否则 libllaisys.so 报 undefined symbol: omp_get_thread_num
end
```

> 注：`add_ldflags("-fopenmp")` 对 shared 库没有进入链接命令行，只有 `add_shflags` 生效；Windows 用 MSVC 时 OpenMP 开关是 `/openmp`，故用 `not is_plat("windows")` 隔离。

## 9. 测试

```bash
xmake                       # 编译（含新模型目标 llaisys-qwen2）
xmake install               # 拷贝 libllaisys.so 到 python 包
uv pip install ./python/    # 重装 Python 包（本地开发流）
python test/test_infer.py --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B --test
```

CI（`test_infer.py --test`）不带 `--model` 时会走 `snapshot_download` 从 Hugging Face 拉权重。本地可用 `HF_ENDPOINT=https://hf-mirror.com` 镜像下载。

全部回归：`test/test_tensor.py`、`test/test_runtime.py`、`test/ops/*.py`、`test/test_infer.py --test` 均通过。
