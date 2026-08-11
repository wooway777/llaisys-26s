# Qwen2 模型构造：Meta 与 Weights 的两条数据流

> 本文只讨论**模型构造与权重加载**：从模型目录中的文件开始，到 Python、ctypes、C API 桥接层、C++ `Qwen2` 对象以及底层 `Tensor` 存储结束。`reset`、`infer`、`step` 和算子执行属于推理阶段，不在本文展开。
>
> 结论先行：`Meta` 与 `Weights` 都来自模型文件，但它们在跨 Python/C++ 边界时是**两种不同类别的数据**。`Meta` 是 Python 能完整创建的标量配置；`Weights` 是 C++ 持有的复杂 Tensor 对象，其原始字节由 Python 提供、具体归属由 C++ 决定。因此，二者不能套用同一种“跨语言结构体”设计。

---

## 1. 模型构造的全景图

调用入口是 `test/test_infer.py`：

```python
def load_llaisys_model(model_path, device_name):
    model = llaisys.models.Qwen2(model_path, llaisys_device(device_name))
    return model
```

`llaisys.models.Qwen2(...)` 进入 `python/llaisys/models/qwen2.py` 中的 Python 包装类。构造函数有两个连续、但性质不同的阶段：

```text
模型目录
├── config.json
│   └── Python 解析 JSON
│       └── Python 填充 LlaisysQwen2Meta（ctypes Structure）
│           └── byref(meta) 传入 llaisysQwen2ModelCreate
│               └── C++ Qwen2 构造：依据 Meta 创建所有空 Tensor 与 vector
│
└── *.safetensors
    └── Python safetensors 库逐个读取 Tensor
        └── 对每一个权重传 name + data_ptr
            └── llaisysQwen2ModelLoadWeight
                └── C++ 解析 name 中的层号与子键
                    └── 找到已经创建好的 Tensor / vector[l]
                        └── Tensor::load 复制原始字节
```

模型构造并不是“Python 把完整模型对象交给 C++”。相反：

1. Python 从文件中读出**配置数值**，交给 C++；
2. C++ 根据配置先建立模型的**骨架**：所有权重 Tensor、每层 vector、KV cache；
3. Python 再从权重文件中读出**原始权重字节**；
4. C++ 根据每块权重的名称，决定这些字节应填入自身骨架中的哪个 Tensor。

---

## 2. 两种数据的根本区别

| 维度 | Meta（模型元数据 / 超参数） | Weights（模型权重） |
|---|---|---|
| 文件来源 | `config.json` | `*.safetensors` |
| 文件内容 | JSON 中的配置标量 | 二进制 Tensor 数据与 Tensor 名称 |
| 示例 | `nlayer=28`、`hidden_size=1536`、`vocab_size=151936` | `model.layers.7.self_attn.q_proj.weight` 的 BF16 矩阵 |
| Python 能否完整理解并创建 | 能；字段是整数、浮点数、枚举 | 不能；C++ 侧最终对象是 `Tensor`、`shared_ptr`、`std::vector` |
| 跨边界传递形式 | 一个 ctypes 结构体的指针：`byref(meta)` | 多次传递：`model handle + name + raw data pointer` |
| C++ 侧如何保存 | `_meta` 中按值保存一份结构体 | `tensor_t` 与 `std::vector<tensor_t>` 成员 |
| C++ 是否需要解释名称 | 不需要；字段已经固定 | 需要；通过权重字符串解析层号与权重类型 |
| FFI 调用数量 | 创建时一次 | 每个 safetensors Tensor 一次 |

最重要的判断标准不是“它们都来自文件”，而是：**Python 能否在调用 C API 前完整地构造该对象。**

- 对 `Meta`，答案是能：它只是固定布局的基础类型字段。
- 对 `Weights`，答案是否定的：真正的权重容器包含 C++ 的 `tensor_t = std::shared_ptr<Tensor>` 和 `std::vector<tensor_t>`，Python 没有能力直接创建或操作这些 C++ 对象。

---

# 第一部分：Meta 的数据流

## 3. Meta 是什么

Meta 是描述“模型应该长成什么样”的一组超参数。例如：层数、隐藏层维度、注意力头数、词表大小、权重数据类型、KV cache 最大长度等。

它不包含任何实际的模型权重值。它的作用是让 C++ 在加载权重之前，知道需要创建多少层、每一个 Tensor 应有多大、KV cache 应有多大。

C API 中的定义位于 `include/llaisys/models/qwen2.h`：

```c
struct LlaisysQwen2Meta {
    llaisysDataType_t dtype;
    size_t nlayer, hs, nh, nkvh, dh, di, maxseq, voc;
    float epsilon, theta;
    int64_t end_token;
};
```

其中所有成员都是基础数据：枚举本质上是整数，`size_t`、`float`、`int64_t` 也都是固定大小的数值类型。它是一个 C ABI 可以稳定传递的 POD（plain old data，普通数据）结构。

## 4. Meta 的来源：`config.json`

Python 包装类的构造函数首先读取 `config.json`。代码在 `python/llaisys/models/qwen2.py`：

```python
model_path = Path(model_path)

with open(model_path / "config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

head_dim = cfg.get("head_dim") or (
    cfg["hidden_size"] // cfg["num_attention_heads"]
)
torch_dtype = getattr(
    torch,
    cfg.get("torch_dtype", "bfloat16"),
    torch.bfloat16,
)
```

这里选择 Python 读取 JSON 是合理的：

- Python 标准库自带 `json`；
- 代码只需读取少量明确的字段；
- 当前 C++ 工程没有 JSON 库；
- 若改由 C++ 读取，需要新增或自行实现 JSON 解析逻辑，但并不会改善 Meta 的跨语言表达。

**需要纠正的理解：**“Python 读 JSON 比 C++ 好”不是绝对规则；它只是本工程当前依赖和职责划分下的合适选择。若未来做纯 C++ 部署，C++ 也完全可以读取 `config.json`，只是需要一个 JSON 解析方案。

## 5. Python 对 Meta 的 ctypes 声明

`ctypes` 层位于 `python/llaisys/libllaisys/models/qwen2.py`：

```python
from ctypes import (
    POINTER, Structure, c_char_p, c_float,
    c_int, c_int64, c_size_t, c_void_p,
)

class LlaisysQwen2Meta(Structure):
    _fields_ = [
        ("dtype", llaisysDataType_t),
        ("nlayer", c_size_t),
        ("hs", c_size_t),
        ("nh", c_size_t),
        ("nkvh", c_size_t),
        ("dh", c_size_t),
        ("di", c_size_t),
        ("maxseq", c_size_t),
        ("voc", c_size_t),
        ("epsilon", c_float),
        ("theta", c_float),
        ("end_token", c_int64),
    ]
```

这是对 C 结构体的 Python **内存布局镜像**，不是 C++ 类的 Python 重写。两端必须同时满足：

1. 字段顺序相同；
2. 每个字段的 C 类型相同；
3. 因而字段偏移、对齐和总字节布局相同。

例如 C 的 `size_t` 对应 Python ctypes 的 `c_size_t`，C 的 `float` 对应 `c_float`，C 的 `int64_t` 对应 `c_int64`。

Python 通过普通 import 使用这个类：

```python
from ..libllaisys.models.qwen2 import LlaisysQwen2Meta
```

这一步与加载 `.so` 不同。它只是在加载一个 Python 模块并得到一个 Python 类；该类恰好能按照 C struct 的布局分配一段内存。

## 6. Python 填充 Meta

同一个构造函数中，Python 直接创建并赋值：

```python
meta = LlaisysQwen2Meta()
meta.dtype = _TORCH_DTYPE_TO_LLAISYS.get(torch_dtype, 19)
meta.nlayer = cfg["num_hidden_layers"]
meta.hs = cfg["hidden_size"]
meta.nh = cfg["num_attention_heads"]
meta.nkvh = cfg["num_key_value_heads"]
meta.dh = head_dim
meta.di = cfg["intermediate_size"]
meta.maxseq = cache_len
meta.voc = cfg["vocab_size"]
meta.epsilon = float(cfg.get("rms_norm_eps", 1e-6))
meta.theta = float(cfg.get("rope_theta", 10000.0))
meta.end_token = int(cfg.get("eos_token_id", 0))
```

这是 Meta 可以采用结构体传递的关键：每个右侧结果最终都是 Python 的整数或浮点数，ctypes 知道如何把它们写入指定字段的 C 兼容字节布局中。

## 7. Meta 穿过 Python/C++ 边界

Python 调用 C 动态库：

```python
self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
    byref(meta),
    int(device),
    None,
    0,
)
```

这里的 `byref(meta)` 很重要：它不是复制一个 Python 字典，也不是序列化 JSON；它传递的是**这段 ctypes struct 内存的地址**。

ctypes 侧事先声明了函数参数类型：

```python
lib.llaisysQwen2ModelCreate.argtypes = [
    POINTER(LlaisysQwen2Meta),
    llaisysDeviceType_t,
    POINTER(c_int),
    c_int,
]
lib.llaisysQwen2ModelCreate.restype = llaisysQwen2Model_t
```

对应的 C API 声明是：

```c
__export struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice);
```

因此，C++ 侧接到的是 `const LlaisysQwen2Meta *meta`，可以直接读取 `meta->nlayer`、`meta->hs` 等字段。

## 8. C API 桥接：Meta 进入真正的 C++ 模型

桥接文件 `src/llaisys/models/qwen2.cc`：

```cpp
struct LlaisysQwen2Model {
    llaisys::model::Qwen2 model;

    explicit LlaisysQwen2Model(
        const LlaisysQwen2Meta &meta,
        llaisysDeviceType_t device,
        int device_id)
        : model(meta, device, device_id) {}
};

struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {
    const int device_id =
        (device_ids != nullptr && ndevice > 0) ? device_ids[0] : 0;
    return new LlaisysQwen2Model(*meta, device, device_id);
}
```

逻辑是：

```text
Python 的 LlaisysQwen2Meta 内存地址
    → C 的 LlaisysQwen2Meta *meta
        → *meta 解引用为 C++ 引用
            → LlaisysQwen2Model 构造
                → 内部 llaisys::model::Qwen2 构造
```

`LlaisysQwen2Model` 是 C API 的不透明包装器；它内部持有真实的 C++ `llaisys::model::Qwen2` 对象。Python 只得到该包装器的地址，并以 `c_void_p` 形式保存：

```python
llaisysQwen2Model_t = c_void_p
```

**需要纠正的理解：**`c_void_p` 并不意味着“Python 传递了一个不清楚类型的数据结构”。它表示 Python 持有一个地址、但不允许/不应该解释该地址所指的对象。它是对象句柄，而不是可供 Python 填充的结构体。

## 9. C++ 如何使用 Meta 创建模型骨架

真实 C++ 类的构造函数位于 `src/models/qwen2/qwen2.cpp`：

```cpp
Qwen2::Qwen2(
    const LlaisysQwen2Meta &meta,
    llaisysDeviceType_t device,
    int device_id)
    : _meta(meta), _device(device), _device_id(device_id) {
    const auto &m = _meta;
    const auto dt = m.dtype;

    _in_embed = createTensor({m.voc, m.hs}, dt);
    _out_embed = nullptr;
    _out_norm_w = createTensor({m.hs}, dt);

    _attn_norm_w.resize(m.nlayer);
    _attn_q_w.resize(m.nlayer);
    _attn_k_w.resize(m.nlayer);
    // ... 其余按层存储的 vector 同样 resize(m.nlayer)

    for (size_t l = 0; l < m.nlayer; l++) {
        _attn_norm_w[l] = createTensor({m.hs}, dt);
        _attn_q_w[l] = createTensor({m.nh * m.dh, m.hs}, dt);
        _attn_k_w[l] = createTensor({m.nkvh * m.dh, m.hs}, dt);
        _attn_v_w[l] = createTensor({m.nkvh * m.dh, m.hs}, dt);
        // ... 创建第 l 层所有权重 Tensor

        _k_cache.push_back(createTensor({m.maxseq, m.nkvh, m.dh}, dt));
        _v_cache.push_back(createTensor({m.maxseq, m.nkvh, m.dh}, dt));
    }
}
```

Meta 的最终作用就在这里：`m.nlayer` 决定 vector 长度和循环次数；`m.voc`、`m.hs`、`m.nh`、`m.dh` 等决定每个 Tensor 的形状；`m.dtype` 决定数据类型；`m.maxseq` 决定 KV cache 大小。

到此为止，C++ 已拥有完整的模型结构，但每个权重 Tensor 的内存只是被分配出来，尚未写入 safetensors 中的数值。

---

# 第二部分：Weights 的数据流

## 10. Weights 是什么

Weights 是模型实际参与乘法、归一化、embedding 的数值矩阵/向量。它们保存在一个或多个 `*.safetensors` 文件中，例如：

```text
model.embed_tokens.weight
model.layers.0.self_attn.q_proj.weight
model.layers.0.mlp.gate_proj.weight
...
model.layers.27.mlp.down_proj.weight
model.norm.weight
lm_head.weight
```

safetensors 是二进制格式，不是可直接用 `json.load` 读出的配置文件。其概念结构是：

```text
[8 字节：JSON header 的长度]
[JSON header：Tensor 名称、dtype、shape、data_offsets]
[连续的原始 Tensor 字节]
```

目前工程选择由 Python 的 `safetensors` 库读取它，而不是让 C++ 自己解析该格式。

## 11. Python 读取 safetensors，并逐块发送字节

权重循环仍位于 `python/llaisys/models/qwen2.py`：

```python
for file in sorted(model_path.glob("*.safetensors")):
    data_ = safetensors.safe_open(str(file), framework="pt", device="cpu")
    for name_ in data_.keys():
        tensor = data_.get_tensor(name_).contiguous()
        LIB_LLAISYS.llaisysQwen2ModelLoadWeight(
            self._model,
            name_.encode("utf-8"),
            tensor.data_ptr(),
        )
```

每一次循环，Python 提供的是三类信息：

| 参数 | 含义 | 为什么需要 |
|---|---|---|
| `self._model` | C++ 模型的 opaque handle | 告诉 C 库：把数据填进哪一个模型实例 |
| `name_.encode("utf-8")` | 权重名称的 `char *` | 告诉 C++：这块字节应归属于哪一层、哪一种权重 |
| `tensor.data_ptr()` | torch Tensor 数据首地址 | 告诉 C++：权重原始字节在哪里 |

`.contiguous()` 的意义是保证 Tensor 在内存中连续排列。C++ 的 `Tensor::load` 只拿到起始地址后，按目标 Tensor 的连续布局复制数据；若 Python 传入的是非连续 torch Tensor，仅靠首地址无法表达其 stride，复制结果就可能错误。

**需要纠正的表述：**Python 并不是“把 Tensor 对象传到 C++”。它只把 Tensor 所在内存的地址传过去。C++ 不认识 PyTorch 的 `Tensor` 类，也不依赖 PyTorch；C++ 只读取该地址所指向的一段连续原始字节。

## 12. 权重 C API 与 ctypes 声明

C 头文件中，权重加载接口是：

```c
__export void llaisysQwen2ModelLoadWeight(
    struct LlaisysQwen2Model *model,
    const char *name,
    const void *data);
```

Python ctypes 对应声明：

```python
lib.llaisysQwen2ModelLoadWeight.argtypes = [
    llaisysQwen2Model_t,
    c_char_p,
    c_void_p,
]
lib.llaisysQwen2ModelLoadWeight.restype = None
```

这里的第三项 `c_void_p` 是“数据源地址”。它不表示一个可以在 Python 中解引用、填字段或遍历的 C++ Tensor；它只允许将内存地址原样传给 C。

另一个当前接口细节值得注意：函数**没有 `nbytes` 参数**。当前实现依赖“目标 C++ Tensor 的形状和 dtype 已由 Meta 创建完成”，所以 `Tensor::load` 按目标 Tensor 自己的 `numel() * elementSize()` 决定复制字节数。

这意味着当前实现默认相信模型文件中的权重名称、形状、dtype 与 Meta 一致。更健壮的接口可以把 `nbytes` 传入并校验，但这属于独立的接口安全/健壮性改进，不改变 Meta 与 Weights 的架构差异。

## 13. C API 桥接：权重从地址进入 C++

桥接层 `src/llaisys/models/qwen2.cc`：

```cpp
void llaisysQwen2ModelLoadWeight(
    struct LlaisysQwen2Model *model,
    const char *name,
    const void *data) {
    model->model.loadWeight(name, data);
}
```

该层不保存权重、不解析权重名称、不读取 safetensors。它只完成两件事：

1. 从 opaque handle 得到 `LlaisysQwen2Model *`；
2. 调用内部 C++ 对象的 `loadWeight(name, data)`。

## 14. C++ 权重的真实存储形态

C++ `Qwen2` 类的成员定义在 `src/models/qwen2/qwen2.hpp`：

```cpp
using tensor_t = std::shared_ptr<Tensor>;

// 标量/全模型唯一权重
 tensor_t _in_embed;
 tensor_t _out_embed;
 tensor_t _out_norm_w;

// 每层一个 Tensor 的权重容器
std::vector<tensor_t> _attn_norm_w;
std::vector<tensor_t> _attn_q_w, _attn_k_w, _attn_v_w, _attn_o_w;
std::vector<tensor_t> _attn_q_b, _attn_k_b, _attn_v_b;
std::vector<tensor_t> _mlp_norm_w;
std::vector<tensor_t> _mlp_gate_w, _mlp_up_w, _mlp_down_w;
```

这里体现了权重与 Meta 的本质差异：

- `_in_embed` 是一个 C++ `std::shared_ptr<Tensor>`；
- `_attn_q_w` 是 `std::vector<std::shared_ptr<Tensor>>`；
- 它们都不是 C ABI 中可按值传递的基础类型；
- vector 的长度由 `Meta.nlayer` 在构造期决定；
- 每个 Tensor 的形状也由 Meta 决定。

因此，权重真正的“结构体”已经存在：它就是 C++ `Qwen2` 类的成员布局。没有必要再额外制造一个平行的 C struct 来复制这些成员。

## 15. C++ 通过权重名称路由到正确的 Tensor

权重加载逻辑位于 `src/models/qwen2/qwen2.cpp`：

```cpp
void Qwen2::loadWeight(const std::string &name, const void *data) {
    if (name == "model.embed_tokens.weight") {
        _in_embed->load(data);
        return;
    }
    if (name == "lm_head.weight") {
        if (!_out_embed) {
            _out_embed = createTensor(
                {_meta.voc, _meta.hs},
                _meta.dtype);
        }
        _out_embed->load(data);
        return;
    }
    if (name == "model.norm.weight") {
        _out_norm_w->load(data);
        return;
    }

    size_t l = 0;
    char rest[256] = {0};
    if (std::sscanf(
            name.c_str(),
            "model.layers.%zu.%255s",
            &l,
            rest) == 2 && l < _meta.nlayer) {
        const std::string key(rest);

        if (key == "self_attn.q_proj.weight") {
            _attn_q_w[l]->load(data);
            return;
        }
        if (key == "mlp.down_proj.weight") {
            _mlp_down_w[l]->load(data);
            return;
        }
        // ... 其他子键同样路由到对应的 vector[l]
    }

    throw std::runtime_error("Qwen2: unknown weight name: " + name);
}
```

以名称 `model.layers.7.self_attn.q_proj.weight` 为例：

```text
Python safetensors 读取该权重
    → name = "model.layers.7.self_attn.q_proj.weight"
    → C++ sscanf 解析出 l = 7
    → rest = "self_attn.q_proj.weight"
    → 匹配 q_proj 分支
    → _attn_q_w[7]->load(data)
```

这就是为什么权重不需要，也不应当由 Python 先组装为一个“28 层权重结构体”：C++ 已经持有 `_attn_q_w` 这个正确长度的 vector，并且 C++ 最清楚 safetensors 的名称应该映射到哪个 `vector[l]`。

## 16. 最终写入：原始字节复制到 C++ Tensor

`_attn_q_w[l]->load(data)` 最终调用 `Tensor::load`，实现位于 `src/tensor/tensor.cpp`：

```cpp
void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());
    auto api = core::context().runtime().api();
    api->memcpy_sync(
        this->data(),
        src_,
        numel() * elementSize(),
        deviceType() == LLAISYS_DEVICE_CPU
            ? LLAISYS_MEMCPY_H2H
            : LLAISYS_MEMCPY_H2D);
}
```

CPU 后端的 `memcpy_sync` 就是：

```cpp
void memcpySync(
    void *dst,
    const void *src,
    size_t size,
    llaisysMemcpyKind_t kind) {
    std::memcpy(dst, src, size);
}
```

因此一块权重的末端数据流是：

```text
Torch 连续内存地址
    → C API const void *data
        → Qwen2::loadWeight(name, data)
            → 已创建的 tensor_t->load(data)
                → Runtime API memcpy_sync
                    → CPU: std::memcpy
                    → 将字节复制到 C++ Tensor 自己拥有的 Storage
```

`safe_open` 中的 torch Tensor 可以在该次 `load` 调用返回后被 Python 释放，因为 C++ 已完成复制；C++ 不保存指向 torch 内存的指针。

---

# 第三部分：为什么旧的 `LlaisysQwen2Weights` 设计不适合当前模型

## 17. 被删除的旧 C 结构

历史提交 `aabf044` 中曾存在：

```cpp
struct LlaisysQwen2Weights {
    llaisysTensor_t in_embed;
    llaisysTensor_t out_embed;
    llaisysTensor_t out_norm_w;   // a.k.a. model.norm.weight
    llaisysTensor_t *attn_norm_w; // a.k.a. input_layernorm.weight
    llaisysTensor_t *attn_q_w;
    llaisysTensor_t *attn_q_b;
    llaisysTensor_t *attn_k_w;
    llaisysTensor_t *attn_k_b;
    llaisysTensor_t *attn_v_w;
    llaisysTensor_t *attn_v_b;
    llaisysTensor_t *attn_o_w;
    llaisysTensor_t *mlp_norm_w; // a.k.a. post_attention_layernorm.weight
    llaisysTensor_t *mlp_gate_w;
    llaisysTensor_t *mlp_up_w;
    llaisysTensor_t *mlp_down_w;
};
```

当时还有：

```c
__export struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(
    struct LlaisysQwen2Model *model);
```

它试图将单个全局权重表示为 `llaisysTensor_t`，将“每层一个”的权重表示为 `llaisysTensor_t *`。

## 18. 旧设计的第一个问题：多层数组没有长度与所有权

旧结构没有明确解决多层模型问题。

`attn_q_w` 的语义本应是：

```text
attn_q_w[0], attn_q_w[1], ..., attn_q_w[nlayer - 1]
```

但结构本身没有：

- `nlayer` 字段告诉调用方数组多长；
- 数组到底由谁分配、谁释放的约定；
- `attn_q_w` 是否与其他数组有相同长度的 ABI 约定；
- C++ `std::vector<tensor_t>` 与 `llaisysTensor_t *` 如何建立安全、长期有效的对应关系。

C++ 当前的做法更自然：先用 `_meta.nlayer` 执行 `std::vector<tensor_t>::resize(nlayer)`，然后在循环中初始化每一层的 Tensor。层数和容器长度由同一个 C++ 对象管理。

## 19. 旧设计的第二个问题：`llaisysTensor_t` 不是 Python 可填的 Tensor

`llaisysTensor_t` 在 C API 中是一个不透明指针：

```c
typedef struct LlaisysTensor *llaisysTensor_t;
```

Python ctypes 会把它表示为：

```python
llaisysTensor_t = c_void_p
```

这意味着 Python 知道它是“一个地址”，但不知道地址后面的 C++/C 对象布局。Python 不能做下面这些事：

```python
# 以下均不是有效的“给 C++ Tensor 赋值”的做法
weight.attn_q_w.some_cpp_member = ...
weight.attn_q_w[7].shape = ...
weight.attn_q_w[7].storage = ...
```

`c_void_p` 可用于**持有或转交**地址，但不能让 Python 解引用并修改 C++ `Tensor` 的内部成员。

这里需要进一步纠正一个常见误区：

> “我把 Tensor 指针写成 `c_void_p`，Python 就可以像 Meta 一样创建并赋值。”

不成立。`LlaisysQwen2Meta` 的每个字段是数值；`c_void_p` 字段只是地址。若 Python 要填该地址，Python 必须先拥有一个真正存在的 `LlaisysTensor` 对象的地址。对于模型内部权重 Tensor，这些对象由 `Qwen2` 构造函数根据 Meta 创建，不是 Python 构造的。

## 20. “ctypes 数组”不能解决 vector 与 Tensor 的问题

Python 的确可以建立 C 风格数组，例如推理输入 token：

```python
ids = (c_int64 * n)(*inputs)
```

它的 C 等价概念是：

```c
int64_t ids[n];
```

这个方式适用于 token，因为 token 是 `int64_t`：Python 能创建它、赋值它，C++ 也能把 `int64_t *` 当作连续整数读取。

但它不能直接解决权重问题：

1. 权重不是一组 `int64_t`，而是不同形状、不同用途的 Tensor；
2. 每个元素若写成 `llaisysTensor_t`，实际只是一个 opaque handle，Python 仍须先拿到对应 Tensor 对象；
3. C++ 的 `std::vector<tensor_t>` 不是 `llaisysTensor_t *`。前者是 C++ 容器，元素是 `std::shared_ptr<Tensor>`；后者只是 C ABI 中一段指针数组。二者不是同一类型，无法自动互相理解；
4. 即使人为传入 C 数组，C++ 仍需写转换循环、定义所有权和生命周期，并最终把它复制/转换成自己的 vector。这样反而制造了冗余的一层平行数据结构。

因此，“用 `(某 ctypes 类型 * n)(...)` 先造数组”是可行的 ctypes 技术，但不是当前权重设计问题的解法。

## 21. 为什么 `Meta` 能用 struct，`Weights` 不能照抄

以下对比是本设计最核心的结论：

```text
Meta:
Python 读 JSON
  → Python 有完整的标量值
  → ctypes 可创建同布局 Structure
  → Python 写全部字段
  → byref(meta) 交给 C++
  → C++ 按值保存/读取字段

Weights:
Python 读 safetensors
  → Python 得到“名称 + 连续原始字节”
  → C++ 已经拥有复杂 Tensor/vector 容器
  → Python 不创建这些 C++ 对象
  → 每次传 name + byte pointer
  → C++ 自行解析 name、选择 vector[l]、复制字节
```

可以把原则表述为：

> ctypes `Structure` 适合跨边界传递**Python 可以完整创建、字段具有稳定 C 布局的普通数据**。它不适合用来重建或暴露 C++ 容器、智能指针、类对象及其内部所有权关系。

权重的“值”当然最终也是字节；但权重的“容器”和“归属”不是普通字节：它们包含 Tensor 的 shape、dtype、Storage、设备、生命周期和按层 vector 索引。当前设计把这部分复杂性留在 C++，只把原始权重字节和名称从 Python 传过去，正是合理的边界切分。

---

# 第四部分：当前设计的职责划分与需求

## 22. 当前设计分别满足了什么需求

### Meta 路径满足的需求

- Python 能方便解析 JSON；
- 只需一次 C API 调用便可传递完整超参数；
- C++ 能先知道模型形状，因而可正确分配 Tensor 与 KV cache；
- 结构体字段固定、简单、可验证、可 ABI 对齐。

### Weights 路径满足的需求

- Python 使用成熟的 `safetensors`/PyTorch 生态读取模型文件；
- C++ 无需依赖 PyTorch、safetensors 或 JSON 库；
- C++ 独占 Tensor 和 vector 的所有权与生命周期；
- 模型可根据 `nlayer` 支持不同层数，而不需要 C header 为每一层写字段；
- 一个统一的 `loadWeight(name, data)` 接口能处理不同层和不同权重类型。

## 23. 当前设计的代价与它不代表设计错误

当前权重路径会发生“每个权重一次 FFI (Foreign Fuction Interface)调用”。这不是因为不能设计 batch API，而是当前选择优先保证：

- C API 很小；
- Python 负责 safetensors 解析；
- C++ 只负责模型存储与路由；
- 不引入 C++ 文件格式解析和第三方依赖。

若未来需求变为“减少 FFI 次数”或“移除 Python 对 safetensors/PyTorch 的加载依赖”，可以再引入：

```c
llaisysQwen2ModelLoadWeightsFromDir(model, model_path)
```

然后由 C++ 解析 safetensors 文件，内部复用现有 `Qwen2::loadWeight(name, data)` 路由逻辑。但这是**加载位置的策略变化**，并不意味着必须恢复 `LlaisysQwen2Weights` 结构体。

---

## 24. 最终总结

模型构造分为两步：

1. **Meta 定义骨架**：Python 从 `config.json` 获得基础标量，填充 ctypes `LlaisysQwen2Meta`，通过 `byref` 一次传给 C++；C++ 根据它创建所有 Tensor 和多层 vector。
2. **Weights 填充骨架**：Python 从 safetensors 获得每块权重的名称和连续原始字节；每次通过 `llaisysQwen2ModelLoadWeight` 传给 C++；C++ 解析名称，定位到自己的 `tensor_t` 或 `std::vector<tensor_t>[layer]`，再复制字节。

因此，`Meta` 与 `Weights` 的不同不在于“一个是文件、另一个也是文件”，而在于：

- `Meta` 是 Python 可完整构造的普通数据；
- `Weights` 的真正容器是 C++ 的复杂对象；
- Python 应传递权重的**字节**，而不是尝试构造或镜像权重的 **C++ 容器**；
- 删除旧 `LlaisysQwen2Weights` 结构体，是为了避免一个既不能可靠表达多层 vector、又不能由 Python 有效填充的冗余镜像。
