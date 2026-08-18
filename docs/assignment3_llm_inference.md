# 作业 #3：大语言模型推理（Qwen2）实现笔记

## 1. 作业概览

本作业要在 LLAISYS 后端用 **C/C++** 实现一个真正能生成文本的因果语言模型——[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)（`Qwen2ForCausalLM`，Qwen2.5 架构），让 Python 包装 `python/llaisys/models/qwen2.py` 用 **argmax 采样**生成与 PyTorch **逐 token 完全一致**的文本。作业 #2 的 7 个算子在这里全部派上用场。

要求与约束：

- **推理逻辑全部在 LLAISYS 后端（C/C++）**。Python 侧禁止用 PyTorch 等框架做前向计算；Python 只负责解析模型目录、把 safetensors 权重喂给后端、驱动生成循环。
- 在 `include/llaisys/models/qwen2.h` 提供模型创建 / 销毁 / 数据加载 / 推理的 C API，在 `src/llaisys/` 实现 C API，并像 `src/ops/` 那样在 `src/models/qwen2/` 组织 C++ 代码；记得在 `xmake.lua` 定义编译过程。
- 在 `python/llaisys/libllaisys/` 为 C API 写 ctypes 包装，用包装函数实现 `python/llaisys/models/qwen2.py`。
- **必须实现 KV-Cache**，否则逐 token 解码会重复重算所有前缀，慢得不可接受。
- 用 `python test/test_infer.py --model <path> --test` 验证（`--test` 把采样参数固定为 `top_k=1`，即 argmax）。

关键约束：`test_infer.py` 用 `assert llaisys_tokens == tokens` 做**完全相等**断言。所以算子的数值精度必须与 PyTorch 对齐到"argmax 结果逐 token 相同"的程度。作业 #2 里为对比测试埋的伏笔（float32 累加、`rope` 全程 float32）正是为了这一步能过。

## 2. 背景：模型架构与权重布局

### 2.1 超参数（来自 `config.json`）

| 字段 | 值 | 说明 |
|------|-----|------|
| `model_type` | `qwen2` | Qwen2.5 架构 |
| `hidden_size` (`hs`) | 1536 | 隐藏维度 |
| `num_hidden_layers` (`nlayer`) | 28 | 层数 |
| `num_attention_heads` (`nh`) | 12 | 注意力头数 |
| `num_key_value_heads` (`nkvh`) | 2 | GQA 的 KV 头数 |
| `head_dim` (`dh`) | 128 | `hs / nh`（config 未给，由 Python 推导） |
| `intermediate_size` (`di`) | 8960 | MLP 中间维度 |
| `vocab_size` (`voc`) | 151936 | 词表大小 |
| `rms_norm_eps` (`epsilon`) | 1e-6 | RMSNorm eps |
| `rope_theta` (`theta`) | 10000 | RoPE 底数 |
| `max_position_embeddings` | 131072 | 模型最长序列 |
| `tie_word_embeddings` | false | **lm_head 与 embedding 不共享** |
| `torch_dtype` | bfloat16 | 全模型 bf16 |
| `eos_token_id` | 151643 | 生成结束符 |

注意 **GQA**：`nkvh=2`，每个 KV 头要被 `nh/nkvh=6` 个 Q 头共享。KV 投影的列数 `kv = nkvh * dh = 256`。

KV-Cache 容量 `maxseq` 取 4096（对齐 `sliding_window`，见 [qwen2.py:48](../python/llaisys/models/qwen2.py#L48)），虽远小于模型的最大位置数，但足够 CI 的 128 步生成。

### 2.2 safetensors 权重清单（339 个张量，约 1.78B 参数，`model.safetensors` 约 3.5GB）

```
model.embed_tokens.weight                   [voc, hs]        → in_embed
lm_head.weight                              [voc, hs]        → out_embed
model.norm.weight                           [hs]             → out_norm_w
model.layers.{l}.input_layernorm.weight     [hs]             → attn_norm_w
model.layers.{l}.self_attn.q_proj.weight    [hs,  hs]  + bias → q_w + q_b
model.layers.{l}.self_attn.k_proj.weight    [kv,  hs]  + bias → k_w + k_b
model.layers.{l}.self_attn.v_proj.weight    [kv,  hs]  + bias → v_w + v_b
model.layers.{l}.self_attn.o_proj.weight    [hs,  hs]         → o_w        （无 bias）
model.layers.{l}.post_attention_layernorm.weight [hs]         → mlp_norm_w
model.layers.{l}.mlp.gate_proj.weight       [di,  hs]         → gate_w
model.layers.{l}.mlp.up_proj.weight         [di,  hs]         → up_w
model.layers.{l}.mlp.down_proj.weight       [hs,  di]         → down_w
```

注意 Qwen2 的 **q/k/v 投影都带 bias**，而 `o_proj` 和三个 MLP 投影都没有——这决定了后面 `linear` 算子必须支持可空 bias（见 [第 8.3 节](#83-linear-可空-bias)）。

### 2.3 单层前向（Qwen2 decoder layer）

```
h_norm = RMSNorm(h, input_layernorm.weight, eps)
q = Linear(h_norm, q_proj);  k = Linear(h_norm, k_proj);  v = Linear(h_norm, v_proj)
q = RoPE(q, theta, pos);     k = RoPE(k, theta, pos)        # 只有 q/k 旋转，v 不旋转
attn = CausalSelfAttention(q, k, v, scale=1/sqrt(dh))       # 在 KV-Cache 上做
h   += Linear(attn, o_proj)                                  # 残差
g   = Linear(RMSNorm(h, post_attention_layernorm), gate_proj)
u   = Linear(RMSNorm(h, post_attention_layernorm), up_proj)
h  += Linear(SwiGLU(g, u), down_proj)                        # 残差
logits = Linear(RMSNorm(h[-1], model.norm), lm_head)         # 只算最后一个位置
```

## 3. 整体架构：Python 前端 ↔ C API ↔ C++ 模型

模型推理逻辑全部下沉到 C++，Python 只是"壳"。四层分工：

```
python/llaisys/models/qwen2.py          # Python 前端：解析模型目录、加载权重、驱动生成循环
        │  ctypes 调用
python/llaisys/libllaisys/qwen2.py      # ctypes 包装：LlaisysQwen2Meta 结构体 + 各函数 argtypes
        │  extern "C"
src/llaisys/qwen2.cc                    # C API：薄封装，把句柄解包成 C++ 对象再转发
        │
src/models/qwen2/qwen2.{hpp,cpp}        # C++ 模型类 Qwen2Model：权重槽、KV-Cache、forward
```

### 3.1 C API 设计（[include/llaisys/models/qwen2.h](../include/llaisys/models/qwen2.h)）

作业给出的是 "你可以随意修改" 的原型。本实现最终提供 6 个 API，全部用**不透明句柄** `LlaisysQwen2Model*`：

| API | 作用 |
|-----|------|
| `llaisysQwen2ModelCreate(meta, device, device_id)` | 建模型：分配 KV-Cache，权重槽留空 |
| `llaisysQwen2ModelDestroy(model)` | 销毁 |
| `llaisysQwen2ModelLoadWeight(model, name, weight)` | 按 safetensors 名字绑定权重张量 |
| `llaisysQwen2ModelReset(model)` | 清空 KV-Cache，开始新一轮生成 |
| `llaisysQwen2ModelInfer(model, token_ids, ntoken)` | 前向 + argmax → 返回下一个 token（贪心解码） |
| `llaisysQwen2ModelForward(model, token_ids, ntoken)` | 前向 → 返回最后一位置 logits 张量（供自定义采样） |

两个关键设计：

1. **`LoadWeight` 按名字绑定，而不是按索引**。`Qwen2Model::loadWeight` 解析 safetensors 名字（`model.layers.{i}.self_attn.q_proj.weight`）填进对应槽位，前端无需关心槽位编号。名字解析见 [第 4 节](#4-权重加载safetensors--设备张量--按名绑定)。
2. **`Infer` 与 `Forward` 分两条推理路径**。`Infer` 把 argmax 留在 C++（用作业 #2 的 `ops::argmax`），适合贪心解码；`Forward` 把整条 logits 交回 Python 做 top-k / top-p / temperature 采样。`--test` 用 `top_k=1` 走贪心路径，全在 C++ 内完成，确定性最强。详见 [第 7 节](#7-推理路径argmax-与自定义采样)。

`llaisysQwen2ModelInfer` 里 argmax 的写法值得一提——它对非 CPU 设备用 runtime 的 `memcpy_sync` 把单个索引拷回主机（[qwen2.cc:50-59](../src/llaisys/qwen2.cc#L50-L59)）：

```cpp
llaisys::ops::argmax(max_idx, max_val, logits);
int64_t next = 0;
if (logits->deviceType() == LLAISYS_DEVICE_CPU) {
    next = *reinterpret_cast<const int64_t *>(max_idx->data());
} else {
    // max_idx 在设备内存里，先拷回主机再读
    llaisys::core::context().runtime().api()->memcpy_sync(
        &next, max_idx->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
}
```

这样同一份 C API 在作业 #4 接 GPU 时不用改 Python 侧。

### 3.2 句柄结构

`LlaisysQwen2Model` 就是 C++ 对象的薄壳（[qwen2.cc:9-11](../src/llaisys/qwen2.cc#L9-L11)）：

```cpp
struct LlaisysQwen2Model {
    llaisys::models::Qwen2Model model;
};
```

`LlaisysQwen2Meta` 是 C 结构体，Python 用 ctypes `Structure` 原样映射（字段顺序、类型必须完全一致，[qwen2.py:17-31](../python/llaisys/libllaisys/qwen2.py#L17-L31)）。`dh` 传 0 时由 C 侧推导为 `hs / nh`：

```cpp
size_t dh = meta->dh ? meta->dh : meta->hs / meta->nh;
```

### 3.3 构建集成：新增 `llaisys-models` 静态库目标

[xmake.lua](../xmake.lua) 里新增一个与 `llaisys-ops` 平行的目标：

```lua
target("llaisys-models")
    set_kind("static")
    add_deps("llaisys-ops")
    add_files("src/models/*/*.cpp")   -- glob 自动收编 src/models/qwen2/
```

`llaisys` 共享库 `add_deps("llaisys-models")`。于是完整依赖链是 `llaisys → llaisys-models → llaisys-ops → llaisys-ops-cpu`——模型层只依赖算子层公开的 `op.hpp`，算子层不感知模型。作业 #4 给算子接 GPU 时，模型层代码可以原样复用。

## 4. 权重加载：safetensors → 设备张量 → 按名绑定

### 4.1 Python 手动解析 safetensors（[qwen2.py:74-98](../python/llaisys/models/qwen2.py#L74-L98)）

没有依赖 `safetensors` Python 库，而是**手读文件**——safetensors 格式足够简单：文件开头 8 字节小端整数是 JSON 头的长度，接着是 JSON 头，之后是原始权重数据，每个张量在头里记录 `data_offsets` 起止：

```python
n = int.from_bytes(f.read(8), "little")     # header 长度
header = json.loads(f.read(n))
data_start = 8 + n
for name, info in header.items():
    start, end = info["data_offsets"]
    f.seek(data_start + start)
    raw = f.read(end - start)               # 该张量的原始字节（bf16 就是裸的 2 字节每元素）
    self._load_one(name, info, raw)
```

`_load_one` 先按形状 / dtype 建一个**模型设备上**的空张量，再 `tensorLoad` 把原始字节拷进去，最后绑定给 C++ 模型：

```python
t = Tensor(shape, dtype=dtype, device=self.device, device_id=self.device_id)
LIB_LLAISYS.tensorLoad(t.lib_tensor(), ctypes.c_char_p(raw))   # memcpy(H2H / H2D)
LIB_LLAISYS.llaisysQwen2ModelLoadWeight(self._handle, name.encode("utf-8"), t.lib_tensor())
self._weights.append(t)                       # ← 关键：Python 侧保住引用
```

> **`self._weights` 列表是关键**：C++ 侧 `tensor_t` 是 `shared_ptr`，但 `llaisysQwen2ModelLoadWeight` 传的句柄只是裸 `llaisysTensor_t`。Python 的 `Tensor.__del__` 会 `tensorDestroy` 释放底层 storage，如果不把这个列表保住，权重张量会在绑定后被 Python 垃圾回收，C++ 侧拿到的就是悬垂指针。让 C++ 侧持有 shared_ptr 副本 + Python 侧列表保活，双保险。

### 4.2 C++ 按名绑定（[qwen2.cpp:70-111](../src/models/qwen2/qwen2.cpp#L70-L111)）

`Qwen2Model::loadWeight(name, weight)` 把名字切成前缀匹配 + 层号解析 + 槽位分配：

```cpp
if (name == "model.embed_tokens.weight") { _in_embed = weight; return true; }
if (name == "lm_head.weight")            { _out_embed = weight; return true; }
if (name == "model.norm.weight")         { _out_norm_w = weight; return true; }

// 解析 "model.layers.{i}.{rest}"
size_t layer = std::stoul(name.substr(a, b - a));
auto &L = _layers[layer];
if (rest == "input_layernorm.weight")           { L.attn_norm_w = weight; return true; }
if (starts_with(rest, "self_attn.")) {
    if (r == "q_proj.weight") { L.q_w = weight; return true; }
    ...
}
```

权重按层存在 `Qwen2LayerWeights` 结构体里（[qwen2.hpp:11-21](../src/models/qwen2/qwen2.hpp#L11-L21)）。注意 `loadWeight` 对 `o_proj.bias`、未知名字返回 `false` 而不是崩溃——前端遍历所有张量时，不认识的张量直接跳过即可。

## 5. 前向推理 `forward()`

`forward(tokens, ntoken)` 是**单一函数同时服务 prefill 和 decode**：调用方传入这一批的 token（prefill 是一整段 prompt，decode 是单个 token），函数把它们接在当前 KV-Cache 末尾一起算。核心流程（[qwen2.cpp:115-210](../src/models/qwen2/qwen2.cpp#L115-L210)）：

```cpp
// 位置号 = 绝对位置 = 已缓存长度 + 批内序号
std::vector<int64_t> pos(ntoken);
for (size_t i = 0; i < ntoken; i++) pos[i] = _cur_len + i;
// 拷成设备上的 int64 张量，供 embedding 和 rope 用

// embedding -> [ntoken, hs]
ops::embedding(hidden, tok_ids, _in_embed);

for (size_t l = 0; l < _nlayer; l++) {
    // 1) attention 块
    ops::rms_norm(normed, hidden, L.attn_norm_w, _eps);
    ops::linear(q,  normed, L.q_w, L.q_b);          // [ntoken, hs]
    ops::linear(k,  normed, L.k_w, L.k_b);          // [ntoken, kv]
    ops::linear(v,  normed, L.v_w, L.v_b);          // [ntoken, kv]

    // 2) reshape 成 [ntoken, nhead, dh]（view 零拷贝）
    tensor_t q3 = q->view({ntoken, _nh,  _dh});
    tensor_t k3 = k->view({ntoken, _nkvh, _dh});
    tensor_t v3 = v->view({ntoken, _nkvh, _dh});

    // 3) RoPE：只有 q/k 旋转；k 旋转后进 cache，v 不旋转
    tensor_t q_rot = createTensor({ntoken, _nh, _dh});
    tensor_t k_rot = createTensor({ntoken, _nkvh, _dh});
    ops::rope(q_rot, q3, pos_ids, _theta);
    ops::rope(k_rot, k3, pos_ids, _theta);

    // 4) 追加进 KV-Cache（见第 6 节）
    copyIntoCache(_k_cache[l], k_rot, _cur_len, ntoken);
    copyIntoCache(_v_cache[l], v3,    _cur_len, ntoken);

    // 5) 在"整段可见历史"上做因果自注意力
    size_t kvlen = _cur_len + ntoken;
    tensor_t k_view = _k_cache[l]->slice(0, 0, kvlen);   // 零拷贝视图
    tensor_t v_view = _v_cache[l]->slice(0, 0, kvlen);
    tensor_t attn = createTensor({ntoken, _nh, _dh});
    ops::self_attention(attn, q_rot, k_view, v_view, _scale);

    // 6) o_proj + 残差
    tensor_t attn2 = attn->view({ntoken, _hs});
    ops::linear(attn_out, attn2, L.o_w, nullptr);         // o_proj 无 bias
    ops::add(hidden2, hidden, attn_out);
    hidden = hidden2;

    // 7) MLP 块：rms_norm -> gate/up -> swiglu -> down -> 残差
    ops::rms_norm(normed2, hidden, L.mlp_norm_w, _eps);
    ops::linear(gate, normed2, L.gate_w, nullptr);
    ops::linear(up,   normed2, L.up_w,   nullptr);
    ops::swiglu(act, gate, up);
    ops::linear(mlp_out, act, L.down_w, nullptr);
    ops::add(hidden3, hidden, mlp_out);
    hidden = hidden3;
}

// 8) 只在最后一个位置做 final norm + lm_head
tensor_t last = hidden->slice(0, ntoken - 1, ntoken);   // [1, hs]
ops::rms_norm(normed_f, last, _out_norm_w, _eps);
tensor_t logits = createTensor({1, _voc});
ops::linear(logits, normed_f, _out_embed, nullptr);

_cur_len += ntoken;
return logits;   // [1, voc]，最后一位置
```

几个值得注意的点：

- **`view` 而不是 `reshape`**：`linear` 输出是连续 `[ntoken, hs]`，`hs = nh*dh`，视图成 `[ntoken, nh, dh]` 不需要拷贝。`view` 失败会断言报错（连续张量一定能 view 成等价拆分）。
- **`rope` 在这里是"写新张量"而非原地**：作业 #2 里 rope 支持原地（`in`/`out` 同一张量），但模型里 k 旋转结果要进 cache、且下一层还要用到未旋转的 `q3` 语义，所以显式写进新张量 `q_rot` / `k_rot`。**v 不旋转**，原样进 cache。
- **`_scale = 1/sqrt(dh)`** 在构造函数里算好（[qwen2.cpp:32](../src/models/qwen2/qwen2.cpp#L32)），传给 self_attention 的点积缩放。
- **lm_head 只在最后位置算**：如果对整批 `[ntoken, voc]` 都算一次 `linear`，prefill 时是巨大浪费（`linear` 是计算量最大的算子）。这里先 `slice` 出最后一行再算 `[1, voc]`，prefill 和 decode 都只算一行。
- `ASSERT` 前置校验（权重已加载、token 数 > 0、KV-Cache 容量足够）在 [qwen2.cpp:116-120](../src/models/qwen2/qwen2.cpp#L116-L120)。

## 6. KV-Cache：分配、追加与零拷贝 attention ⭐

### 6.1 分配与重置

构造时每个 layer 分配两个 `[maxseq, nkvh, dh]` 的连续张量（[qwen2.cpp:35-40](../src/models/qwen2/qwen2.cpp#L35-L40)）：

```cpp
_k_cache.push_back(Tensor::create({maxseq, nkvh, dh}, dtype, device, device_id));
_v_cache.push_back(Tensor::create({maxseq, nkvh, dh}, dtype, device, device_id));
```

`reset()` **只把 `_cur_len` 置 0**（[qwen2.cpp:113](../src/models/qwen2/qwen2.cpp#L113)），不清零内存——因为所有读取都通过"长度受限的切片视图"，旧数据永远不会被读到。

### 6.2 追加：一次 memcpy

新算出的 `k_rot` / `v3` 是 `[ntoken, nkvh, dh]` 连续张量，cache 是 `[maxseq, nkvh, dh]` 连续张量，所以追加就是**把 ntoken 行整体拷进 cache 的 `_cur_len` 行起始处**：

```cpp
void Qwen2Model::copyIntoCache(tensor_t cache, const tensor_t &src,
                               size_t offset_rows, size_t nrows) const {
    size_t row_elems = _nkvh * _dh;
    size_t bytes = nrows * row_elems * utils::dsize(_dtype);
    std::byte *dst = cache->data() + offset_rows * row_elems * esize;
    core::context().runtime().api()->memcpy_sync(dst, src->data(), bytes, kind);  // H2H / D2D
}
```

行主序布局让 `[ntoken, nkvh, dh]` 就是 cache 里"按行排列的一段"，`src` 的第一行恰好接在 `dst` 上，一条 `memcpy` 搞定，没有跨行搬移。

### 6.3 零拷贝 slice 视图：不需要 `rearrange` ⭐

作业 #2 顺带实现了 `rearrange`，原本预想 KV-Cache 要把非连续视图拷回连续布局。但本实现**完全没有用到 `rearrange`**，靠的是 `Tensor::slice` 的零拷贝视图：

```cpp
tensor_t k_view = _k_cache[l]->slice(0, 0, kvlen);
```

`slice(0, 0, kvlen)` 只改 `_offset` 和 `shape[0]`，**strides 原样保留**（[tensor.cpp:300-309](../src/tensor/tensor.cpp#L300-L309)）。cache 是连续的 `[maxseq, nkvh, dh]`，取其前 `kvlen` 行后仍满足"行主序连续"的定义（`isContiguous()` 为真），于是能通过 `self_attention` 算子的连续断言，而 `data()` 返回的指针已含偏移、直接指向可见段的开头。

效果：**attention 直接读 cache 的前 `kvlen` 行，全程零拷贝**。decode 时每步只算一个 query，k/v 的可见长度自动 = 历史 + 自己，不需要维护任何"偏移游标"传给算子。

### 6.4 因果上界：`i + (kvlen - qlen)`

`self_attention` 内部（作业 #2 已实现）用 `last = i + (kvlen - qlen)` 作为第 `i` 个 query 可见 key 的上界。套到本模型的两种场景：

- **prefill**（`_cur_len = 0`，`qlen = kvlen = ntoken`）：`last = i`，标准下三角。
- **decode**（`ntoken = 1`，`qlen = 1`，`kvlen = _cur_len + 1`）：`last = 0 + kvlen - 1 = kvlen - 1`，单个 query 看到**全部**已缓存历史 + 自己。

KV-Cache 的本质是把"重新算一遍前缀"换成"前缀的 k/v 已在内存里"，而 `kvlen - qlen` 正是历史长度——因果掩码自动把历史 token 全部放行。

## 7. 推理路径：argmax 与自定义采样

`generate()` 根据采样参数选两条路（[qwen2.py:161-180](../python/llaisys/models/qwen2.py#L161-L180)）：

```python
greedy = top_k is None or top_k == 1
self._reset()
tokens = list(inputs)

def step(ids):
    if greedy:
        return self._infer(ids)      # 全 C++：forward + argmax
    return self._sample(ids, top_k, top_p, temperature)  # forward + numpy 采样

nxt = step(tokens)                    # prefill：处理整段 prompt，返回第一个新 token
while n < max_new_tokens:
    tokens.append(nxt)
    if nxt == self.end_token: break
    nxt = step([nxt])                 # decode：每步只算一个新 token
```

### 7.1 贪心路径 `_infer`：argmax 留在 C++

`top_k=1` 时走 `llaisysQwen2ModelInfer`，整个前向 + `ops::argmax` 都在 C++，Python 只收到一个 `int64`。`--test` 模式（CI 用）就是这个路径，**确定性最强**——没有任何随机数、没有 Python 侧浮点转换。

### 7.2 采样路径 `_forward`：logits 回 Python

`top_k > 1` 时走 `llaisysQwen2ModelForward` 拿回 `[1, voc]` 的 logits 句柄，`_logits_to_float` 做两件事（[qwen2.py:112-126](../python/llaisys/models/qwen2.py#L112-L126)）：

```python
ptr = LIB_LLAISYS.tensorGetData(logits_handle)
nbytes = self.voc * 2                              # bf16 = 2 字节
kind = MemcpyKind.H2H if self.device == DeviceType.CPU else MemcpyKind.D2H
raw = (ctypes.c_uint8 * nbytes)()
RuntimeAPI(self.device).memcpy_sync(raw, ptr, nbytes, kind)   # 拷回主机
u = np.frombuffer(raw, dtype=np.uint16)
# bf16 是 fp32 的高 16 位，左移 16 位即得 fp32 的位模式
return np.frombuffer((u.astype(np.uint32) << 16).tobytes(), dtype=np.float32).copy()
```

然后 `_sample` 在 numpy 里做 temperature 缩放、top-k（`np.partition` 取第 k 大）、数值稳定 softmax、top-p（nucleus）截断后 `np.random.choice` 采样。

> **设备无关性**：非 CPU 设备上 logits 在显存里，必须用 runtime `memcpy_sync` 拷回主机（`D2H`）才能被 numpy 读到。CPU 则是 `H2H`。这正是作业 #4 接 GPU 时不用改采样逻辑的原因。

## 8. 配套改动

### 8.1 types.hpp：快速 bf16/f16 位运算转换

模型全 bf16 跑，每个算子的热循环都高频调用 `cast<float>` / `cast<T>`。原实现走非内联的 `_bf16_to_f32`（在 .cpp 里），编译器无法内联。本作业在 [types.hpp:120-189](../src/utils/types.hpp#L120-L189) 加了**可内联**的位运算版本并让 `cast` 模板改走它们：

- `bf16_to_f32`：`u16 << 16` 直接作为 fp32 位模式（bf16 就是 fp32 截断尾数）。
- `f32_to_bf16`：**round-to-nearest-even**——`(bits + 0x7FFF + ((bits>>16)&1)) >> 16`，比直接截断更接近 torch 的 bf16 转换，对逐 token 精确对齐有帮助。
- `f16_to_f32` / `f32_to_f16`：完整处理非规格化数、无穷、NaN 的手写 IEEE 转换。

非内联版本 `_f16_to_f32` 等保留以维持 ABI。对 1.5B 模型全 bf16 的推理，这套内联转换是性能关键。

### 8.2 激活 OpenMP

作业 #2 里 `linear` / `self_attention` 的 `#pragma omp parallel for` 是**休眠**的（没编译 `-fopenmp`）。本作业在构建里把 OpenMP 打开：

- [xmake/cpu.lua](../xmake/cpu.lua)：`add_cxflags("-fPIC", "-Wno-unknown-pragmas", "-fopenmp")`
- [xmake.lua](../xmake.lua)：`llaisys` 目标加 `add_ldflags("-fopenmp", {force = true})` / `add_shflags(...)`

于是 `linear` 的 `collapse(2)` 并行和 `self_attention` 的逐 query 并行真正生效。实测 128 步生成比单线程 PyTorch 还快（见 [第 9 节](#9-构建与测试)）。

### 8.3 `linear` 可空 bias

`o_proj` 和三个 MLP 投影没有 bias，但算子签名是裸指针 `tensor_t bias`。分发层和 Python 包装都改成**可空**（[ops.cc:26-27](../src/llaisys/ops.cc#L26-L27)）：

```cpp
llaisys::tensor_t bias_t = bias ? bias->tensor : nullptr;
llaisys::ops::linear(out->tensor, in->tensor, weight->tensor, bias_t);
```

Python 侧 `Ops.linear` 同理（`bias.lib_tensor() if bias is not None else None`）。算子内部 `bias` 为 `nullptr` 时跳过加法（作业 #2 已支持）。

## 9. 构建与测试

```bash
xmake && xmake install      # 拷贝 .so 到 python/llaisys/libllaisys/
# 模型权重从本机缓存路径加载（本地 safetensors 目录）
.venv/bin/python test/test_infer.py --model <模型目录> --test
```

`--test` 固定 `top_k=1, top_p=1.0, temperature=1.0`，即贪心 argmax；脚本分别用 HuggingFace transformers 和 LLAISYS 各生成一遍，断言 `assert llaisys_tokens == tokens`（**逐 token 完全相等**）。

在 `DeepSeek-R1-Distill-Qwen-1.5B`（bf16，28 层，CPU）上实测结果：

```
=== Answer ===      (PyTorch, 128 个新 token)
Tokens: [151646, 151644, 15191, 525, 498, 30, 151645, ...]
Contents: <｜User｜>Who are you?<｜Assistant｜><think> ... </think> ...
Time elapsed: 8.10s

=== Your Result ===  (LLAISYS)
Tokens: [151646, 151644, 15191, 525, 498, 30, 151645, ...]   ← 与 PyTorch 完全一致
Contents: <｜User｜>Who are you?<｜Assistant｜><think> ... </think> ...
Time elapsed: 6.42s

Test passed!
```

- 两段 token 序列**逐位相同**，含 `<think>` 思维链内容。
- LLAISYS 128 步生成 6.42s，比 PyTorch 的 8.10s 还快约 1.7s（OpenMP + 只算最后位置 lm_head + KV-Cache 的合力）。

## 10. 心得与踩坑

1. **KV-Cache 用 slice 视图，不需要 `rearrange`**：一开始参照 `rearrange` 的思路以为要"拷回连续布局"，后来发现 `slice` 已经保持 strides、`data()` 已含偏移，前缀切片天然连续，直接传给 `self_attention` 即可。**零拷贝**、代码也更短。这个"先想清楚张量布局再决定要不要搬数据"的意识比任何算子都值钱。

2. **`rope` 写新张量而非原地**：作业 #2 的 rope 支持原地，但模型里 `k_rot` 要进 cache、语义上 `q3` 还要留着（其实下一行不用了，但显式写新张量让数据流清晰、不会污染后续算子），而且 `v` 根本不旋转。**逐 tensor 想清楚：哪些要旋转、旋转结果去哪。**

3. **lm_head 只算最后一个位置**：一开始照着直觉对整批 `[ntoken, voc]` 做 `linear`，prefill 阶段 `(prompt_len, 151936)` 的矩阵乘是天文数字。改成 `hidden->slice(0, ntoken-1, ntoken)` 后，prefill 和 decode 统一只算一行，**这是除 KV-Cache 外最大的省算力点**。写模型时"只在必要位置算必要的输出"是基本盘。

4. **因果上界靠 `kvlen - qlen` 自动放行历史**：self_attention 的 `last = i + (kvlen - qlen)` 在 prefill（下三角）和 decode（全可见）两种场景下自动正确，模型层**不需要**给算子传任何"当前长度游标"。这说明作业 #2 的算子接口设计（把 kvlen 暴露给算子）是特意为 KV-Cache 留的。

5. **Python 必须保住权重张量的引用**：`tensor_t` 是 `shared_ptr`，但 C 句柄是裸指针；Python 侧 `Tensor.__del__` 会释放 storage。`self._weights` 列表是防悬垂的关键，漏掉就会随机段错误——这类"所有权边界"问题在跨语言接口里最隐蔽。

6. **`--test` 的贪心路径要全 C++**：`assert llaisys_tokens == tokens` 是逐 token 相等断言。`top_k=1` 时走 `llaisysQwen2ModelInfer`（forward + `ops::argmax` 全在 C++），没有 numpy 中间转换、没有随机数，确定性最强。这也把"算子数值精度必须对齐 torch 到 argmax 相同"的压力集中在 C++ 侧——作业 #2 的 float32 累加和 rope float32 纪律在此兑现。

7. **bf16 转换要内联 + round-to-nearest-even**：全模型 bf16 跑，热循环里每次 `cast<float>` 都要做位运算转换，非内联版本是性能杀手；`f32_to_bf16` 用 round-to-nearest-even（而非截断）也让转换结果更贴近 torch，对逐 token 对齐更稳。

8. **OpenMP 是"预留的优化位"**：作业 #2 埋下的 `#pragma omp parallel for` 本作业一行代码没改，只在构建里打开 `-fopenmp` 就生效。**写内核时就把并行 pragma 标好，比事后加更安全**（配合 `-Wno-unknown-pragmas`，不开 OpenMP 时也不报错）。

9. **C API 设计成设备无关**：`Infer` 里 argmax 索引对非 CPU 设备用 runtime `memcpy_sync(D2H)` 拷回主机；`Forward` 返回 logits 后 Python 按设备类型选 `H2H/D2H` 拷回。这些分支写一次，作业 #4 接 GPU 时模型层、采样层都不用动。

10. **权重加载可以不依赖 `safetensors` 库**：safetensors 格式就是"8 字节头长 + JSON 头 + 数据段"，手动解析十几行代码，还顺带绕开了依赖版本问题。理解一个简单二进制格式的成本远低于引入一个包。
