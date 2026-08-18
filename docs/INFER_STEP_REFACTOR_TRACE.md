# Infer/Step 合并思想实验：动态库全链路与重构影响分析

> 本文不修改推理代码，只通过“假设把 `Infer` 与 `Step` 合并为一个完整生成接口”的方式，逆向梳理 Python → ctypes → C API → C++ 模型 → Tensor/算子的完整链路。
>
> 重点不是最终是否应该这样改，而是观察：一个看似简单的函数签名变化，为什么会贯穿多个目录、多个文件和多个 ABI 边界。

---

## 1. 当前 Infer/Step 的真实调用链

测试入口位于 `test/test_infer.py`：

```python
model = load_llaisys_model(model_path, args.device)

llaisys_tokens, llaisys_output = llaisys_infer(
    args.prompt,
    tokenizer,
    model,
    max_new_tokens=args.max_steps,
    top_p=top_p,
    top_k=top_k,
    temperature=temperature,
)
```

测试辅助函数 `llaisys_infer` 位于 `test/test_infer.py`：

```python
def llaisys_infer(
    prompt, tokenizer, model, max_new_tokens=128,
    top_p=0.8, top_k=50, temperature=0.8
):
    input_content = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = tokenizer.encode(input_content)

    outputs = model.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
    )

    return outputs, tokenizer.decode(outputs, skip_special_tokens=True)
```

这里的 `model.generate` 不是 C 函数，而是 Python 高层类 `Qwen2` 的方法：

```text
test/test_infer.py::llaisys_infer
    → python/llaisys/models/qwen2.py::Qwen2.generate
        → Qwen2.reset
            → llaisysQwen2ModelReset
        → llaisysQwen2ModelInfer（一次 prefill）
        → 多次 llaisysQwen2ModelStep（逐 token decode）
        → Python list
```

当前 Python `generate` 的核心代码是：

```python
def generate(
    self,
    inputs: Sequence[int],
    max_new_tokens: int = None,
    top_k: int = 1,
    top_p: float = 0.8,
    temperature: float = 0.8,
):
    if max_new_tokens is None:
        max_new_tokens = 128

    if len(inputs) + max_new_tokens > self._cache_len:
        raise ValueError(
            f"prompt({len(inputs)}) + max_new_tokens({max_new_tokens}) "
            f"exceeds KV cache length {self._cache_len}"
        )

    self.reset()

    n = len(inputs)
    ids = (c_int64 * n)(*inputs)

    nxt = LIB_LLAISYS.llaisysQwen2ModelInfer(
        self._model, ids, n
    )

    out = list(inputs) + [int(nxt)]
    steps = 1

    while nxt != self._end_token and steps < max_new_tokens:
        nxt = LIB_LLAISYS.llaisysQwen2ModelStep(
            self._model, nxt
        )
        out.append(int(nxt))
        steps += 1

    return out
```

当前控制流是：

```text
reset
  → Infer(prompt tokens)
      → forward(prompt)
      → argmax(last logits)
      → 返回第一个新 token
  → Step(previous token)
      → forward(one token)
      → argmax(last logits)
      → 返回下一个 token
  → Python while 判断 EOS / 最大生成长度
```

因此，当前 Python `generate` 同时承担两种职责：

1. 调用底层单次推理函数；
2. 管理生成循环、输出列表和终止条件。

---

## 2. 所有 `qwen2` 文件的分层对照

仓库中出现多个 `qwen2` 文件，并不是重复实现同一个东西，而是同一模型在不同边界层的不同表示。

| 文件 | 层级 | 作用 | 是否包含真正模型计算 |
|---|---|---|---|
| `test/test_infer.py` | 测试/调用层 | 调用 `llaisys.models.Qwen2`，比较 HF 与 llaisys 结果 | 否 |
| `python/llaisys/models/qwen2.py` | Python 高层业务封装 | 读取配置、权重，管理 Python 生成流程 | 否，负责流程编排 |
| `python/llaisys/models/__init__.py` | Python 命名空间 | 将 `.qwen2` 中的 `Qwen2` 暴露为 `llaisys.models.Qwen2` | 否 |
| `python/llaisys/libllaisys/models/qwen2.py` | Python ctypes 声明层 | 声明 C struct、opaque handle、函数参数和返回类型 | 否 |
| `python/llaisys/libllaisys/models/__init__.py` | ctypes 模块命名空间 | 暴露 `LlaisysQwen2Meta` 与 `load_qwen2` | 否 |
| `include/llaisys/models/qwen2.h` | C API 公共头文件 | 声明动态库对外暴露的 struct 和函数 | 否，只是 ABI 合约 |
| `src/llaisys/models/qwen2.cc` | C/C++ 桥接层 | 将 C 句柄解包，并转发给 C++ `Qwen2` 类 | 通常不包含模型算法 |
| `src/models/qwen2/qwen2.hpp` | C++ 模型类声明 | 声明真正的 `llaisys::model::Qwen2` 类、成员和方法 | 声明模型逻辑 |
| `src/models/qwen2/qwen2.cpp` | C++ 模型实现层 | 实现构造、权重加载、`infer`、`step`、`forward` | 是，组织模型前向 |

可以用下面的路径语义记忆：

```text
python/llaisys/
    Python 用户看到的高层 API

python/llaisys/libllaisys/
    Python 不直接展示的 ctypes 胶水层

include/llaisys/
    给 C/C++ 编译器和外部调用者看的公共 ABI 声明

src/llaisys/
    动态库出口：C API 转发到 C++ 内部对象

src/models/
    真正的 C++ 模型类

src/ops/、src/tensor/、src/core/、src/device/
    模型所依赖的算子、Tensor、内存和设备后端
```

### 文件名后缀的含义
`.h` 与 `.hpp` 都是头文件，但分工不同：

- `.h` 放在 `include/`，面向外部 C ABI，避免暴露 C++ 类、模板和 `std::vector`；
- `.hpp` 放在 `src/`，面向 C++ 内部，可以使用类、引用、模板、`std::vector` 和 `shared_ptr`。

`.cc` 与 `.cpp` 都是 C++ 源文件，但目录体现职责：

- `src/llaisys/*.cc` 是共享库导出的 C API 入口；
- `src/models/**/*.cpp` 是模型内部实现；
- `.cc` 不代表语言不同，主要是项目对“接口桥接层”和“内部实现层”的命名区分。

---

## 3. 编译阶段：C++ 如何变成 `libllaisys.so`

### 3.1 公共 C API 声明

`include/llaisys/models/qwen2.h`：

```c
#include "../tensor.h"

__C {
    struct LlaisysQwen2Meta {
        llaisysDataType_t dtype;
        size_t nlayer, hs, nh, nkvh, dh, di, maxseq, voc;
        float epsilon, theta;
        int64_t end_token;
    };

    struct LlaisysQwen2Model;

    __export struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int *device_ids,
        int ndevice);

    __export void llaisysQwen2ModelDestroy(
        struct LlaisysQwen2Model *model);

    __export void llaisysQwen2ModelLoadWeight(
        struct LlaisysQwen2Model *model,
        const char *name,
        const void *data);

    __export void llaisysQwen2ModelReset(
        struct LlaisysQwen2Model *model);

    __export int64_t llaisysQwen2ModelInfer(
        struct LlaisysQwen2Model *model,
        int64_t *token_ids,
        size_t ntoken);

    __export int64_t llaisysQwen2ModelStep(
        struct LlaisysQwen2Model *model,
        int64_t token_id);
}
```

`__C` 展开为 `extern "C"`，避免 C++ 名字修饰；`__export` 控制符号进入共享库的动态符号表。

### 3.2 构建脚本链接各层

`xmake.lua` 最终共享库 target：

```lua
target("llaisys")
    set_kind("shared")
    add_deps("llaisys-utils")
    add_deps("llaisys-device")
    add_deps("llaisys-core")
    add_deps("llaisys-tensor")
    add_deps("llaisys-ops")
    add_deps("llaisys-models")

    add_files("src/llaisys/*.cc")
    add_files("src/llaisys/models/*.cc")
    set_installdir(".")
```

构建依赖方向：

```text
utils → device → core → tensor → ops → models
                                      ↓
                         src/llaisys/*.cc 桥接出口
                                      ↓
                              libllaisys.so
```

这里要区分“编译进动态库”和“Python 声明函数”：

- C++ 编译器把 `qwen2.cpp`、`qwen2.cc` 等源文件编译、链接成机器码；
- `libllaisys.so` 保存真正的函数实现；
- Python ctypes 文件不包含 C++ 实现，只告诉 Python 如何调用已经存在的符号。

---

## 4. Python 导入阶段：名字绑定与动态库加载

### 4.1 顶层 `llaisys` 包

`python/llaisys/__init__.py`：

```python
from .runtime import RuntimeAPI
from .libllaisys import DeviceType
from .libllaisys import DataType
from .libllaisys import MemcpyKind
from .tensor import Tensor
from .ops import Ops
from . import models
from .models import *
```

所以测试代码可以写：

```python
import llaisys
llaisys.models.Qwen2(...)
```

而不必写完整的内部文件路径。

### 4.2 Python 高层模型命名空间

`python/llaisys/models/__init__.py`：

```python
from .qwen2 import Qwen2
```

这条语句完成名字绑定：

```text
llaisys.models.qwen2.Qwen2
    → 绑定为
llaisys.models.Qwen2
```

因此 `models` 是模型集合的命名空间，`Qwen2` 是其中一个公开模型类。

### 4.3 `libllaisys` 加载共享库

`python/llaisys/libllaisys/__init__.py`：

```python
def load_shared_library():
    lib_dir = Path(__file__).parent

    if sys.platform.startswith("linux"):
        libname = "libllaisys.so"
    elif sys.platform == "win32":
        libname = "llaisys.dll"
    elif sys.platform == "darwin":
        libname = "llaisys.dylib"
    else:
        raise RuntimeError("Unsupported platform")

    lib_path = os.path.join(lib_dir, libname)
    return ctypes.CDLL(str(lib_path))


LIB_LLAISYS = load_shared_library()
load_runtime(LIB_LLAISYS)
load_tensor(LIB_LLAISYS)
load_ops(LIB_LLAISYS)
load_qwen2(LIB_LLAISYS)
```

执行顺序是：

```text
import llaisys
    → import llaisys.libllaisys
        → load_shared_library()
            → ctypes.CDLL(".../libllaisys.so")
                → 得到 LIB_LLAISYS
        → load_runtime(LIB_LLAISYS)
        → load_tensor(LIB_LLAISYS)
        → load_ops(LIB_LLAISYS)
        → load_qwen2(LIB_LLAISYS)
```

`ctypes.CDLL` 与 `load_qwen2` 的职责不同：

| 操作 | 做什么 | 不做什么 |
|---|---|---|
| `ctypes.CDLL(path)` | 把 `.so` 加载进当前 Python 进程，允许按符号名找到函数 | 不知道参数布局和返回类型 |
| `load_qwen2(lib)` | 给已找到的 C 函数设置 `argtypes/restype` | 不实现 C++ 函数，也不重新加载 `.so` |
| `LlaisysQwen2Meta(Structure)` | 在 Python 中创建一块符合 C 布局的内存 | 不创建 C++ `Qwen2` 对象 |

### 4.4 ctypes 模型声明文件

`python/llaisys/libllaisys/models/qwen2.py`：

```python
llaisysQwen2Model_t = c_void_p

class LlaisysQwen2Meta(Structure):
    _fields_ = [
        ("dtype", llaisysDataType_t),
        ("nlayer", c_size_t),
        # ... 与 C struct 一一对应
        ("end_token", c_int64),
    ]
```

`load_qwen2` 只负责声明：

```python
def load_qwen2(lib):
    lib.llaisysQwen2ModelCreate.argtypes = [
        POINTER(LlaisysQwen2Meta),
        llaisysDeviceType_t,
        POINTER(c_int),
        c_int,
    ]
    lib.llaisysQwen2ModelCreate.restype = llaisysQwen2Model_t

    lib.llaisysQwen2ModelInfer.argtypes = [
        llaisysQwen2Model_t,
        POINTER(c_int64),
        c_size_t,
    ]
    lib.llaisysQwen2ModelInfer.restype = c_int64

    lib.llaisysQwen2ModelStep.argtypes = [
        llaisysQwen2Model_t,
        c_int64,
    ]
    lib.llaisysQwen2ModelStep.restype = c_int64
```

这些声明让 ctypes 知道：

- `model` 是一个 opaque pointer；
- `token_ids` 是 `int64_t *`；
- `ntoken` 是 `size_t`；
- 当前 Infer/Step 返回一个 `int64_t`。

---

## 5. C API 桥接：opaque handle 如何转发到 C++

桥接文件 `src/llaisys/models/qwen2.cc`：

```cpp
struct LlaisysQwen2Model {
    llaisys::model::Qwen2 model;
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

int64_t llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {
    return model->model.infer(token_ids, ntoken);
}

int64_t llaisysQwen2ModelStep(
    struct LlaisysQwen2Model *model,
    int64_t token_id) {
    return model->model.step(token_id);
}
```

Python 保存的 `self._model` 并不是 Python 对象，而是 C++ wrapper 的地址：

```text
Python c_void_p
    → struct LlaisysQwen2Model *
        → llaisys::model::Qwen2 model
```

桥接层的职责只有 ABI 转换和对象解包：

```text
C 类型：int64_t *、const void *、opaque pointer
    ↓
C++ 类型：const int64_t *、tensor_t、Qwen2::method
```

它不应该承载完整模型算法；模型算法位于 `src/models/qwen2/qwen2.cpp`。

---

# 第三部分：Infer 与 Step 合并的思想实验

## 6. 重构目标

当前接口是：

```text
Infer(prompt token array, prompt length)
    → 只处理 prompt
    → 返回第一个新 token

Step(previous token)
    → 只处理一个 token
    → 返回下一个 token
```

思想实验目标是改成一个完整生成接口：

```text
Infer(prompt token array, prompt length, max_new_tokens)
    → prefill prompt
    → 不断 decode
    → 遇到 EOS 或达到最大长度时停止
    → 返回完整输出 token 数组
```

关键变化不是“把两个函数的代码拼在一起”，而是把**生成循环的控制权从 Python 移到 C++**。


修改后需要搜索调用点：

```text
Python 高层 Qwen2.generate
ctypes load_qwen2
C API qwen2.h
C bridge qwen2.cc
C++ Qwen2
测试和其他外部调用者
```
`.h` 是 C/C++ 编译侧的 ABI 合约；ctypes 声明是 Python 侧的 ABI 合约。两者都属于 ABI 合约，必须对齐。只改 C++ `.cpp` 而不改 `.h` 和 ctypes 声明，会造成调用方与动态库对函数签名的理解不一致。

---

## 7. 第一层影响：Python 高层 `Qwen2.generate`

### 当前控制流

```python
nxt = LIB_LLAISYS.llaisysQwen2ModelInfer(
    self._model, ids, n
)

out = list(inputs) + [int(nxt)]
steps = 1

while nxt != self._end_token and steps < max_new_tokens:
    nxt = LIB_LLAISYS.llaisysQwen2ModelStep(
        self._model, nxt
    )
    out.append(int(nxt))
    steps += 1

return out
```

### 思想实验中的 Python 形态

如果 C++ 新的 Infer 自己完成循环，Python 高层可以变成：

```python
n = len(inputs)
ids = (c_int64 * n)(*inputs)

outputs = LIB_LLAISYS.llaisysQwen2ModelInfer(
    self._model,
    ids,
    n,
    max_new_tokens,
)

return outputs
```

此时 Python 不再负责：

- 调用 Step；
- 维护 `nxt`；
- 判断 EOS；
- 维护 `steps`；
- append 输出 token。

控制流变成：

```text
Python generate
    → 一次 C Infer
        → C++ prefill
        → C++ decode while loop
        → C++ 返回完整输出
```

### 这里的一个重要纠正

不能只说“返回值改成数组指针”就结束。原来的返回值是一个整数：

```python
restype = c_int64
```

而完整输出至少需要两部分信息：

1. 数组首地址；
2. 数组有效长度。

因此单独返回一个 `c_void_p` 不够。Python 只知道一个地址，不知道应该读取多少个 token，也不知道由谁释放这块内存。

---

## 8. 第二层影响：ctypes 声明文件

当前 `python/llaisys/libllaisys/models/qwen2.py`：

```python
lib.llaisysQwen2ModelInfer.argtypes = [
    llaisysQwen2Model_t,
    POINTER(c_int64),
    c_size_t,
]
lib.llaisysQwen2ModelInfer.restype = c_int64
```

思想实验中，输入参数确实需要增加 `max_new_tokens`：

```python
lib.llaisysQwen2ModelInfer.argtypes = [
    llaisysQwen2Model_t,
    POINTER(c_int64),
    c_size_t,  # ntoken
    c_size_t,  # max_new_tokens
]
```

但返回类型不能简单写成：

```python
lib.llaisysQwen2ModelInfer.restype = c_void_p
```

因为这只描述了“返回一个地址”，没有描述：

- token 数量；
- 数组所有权；
- 释放函数；
- 返回数组是否包含 prompt；
- 生成失败时如何表示。

### 更合理的 C ABI 设计一：调用方提供输出缓冲区

```c
__export int llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens,
    int64_t *output_ids,
    size_t output_capacity,
    size_t *output_size);
```

ctypes 声明：

```python
lib.llaisysQwen2ModelInfer.argtypes = [
    llaisysQwen2Model_t,
    POINTER(c_int64),
    c_size_t,
    c_size_t,
    POINTER(c_int64),
    c_size_t,
    POINTER(c_size_t),
]
lib.llaisysQwen2ModelInfer.restype = c_int
```

Python 调用：

```python
capacity = n + max_new_tokens
output_ids = (c_int64 * capacity)()
output_size = c_size_t()

status = LIB_LLAISYS.llaisysQwen2ModelInfer(
    self._model,
    ids,
    n,
    max_new_tokens,
    output_ids,
    capacity,
    byref(output_size),
)

if status != 0:
    raise RuntimeError("Qwen2 inference failed")

return [output_ids[i] for i in range(output_size.value)]
```

这种方式的优点是所有权清晰：

```text
Python 分配 output_ids
    → C++ 只写入 output_ids
    → Python 读取 output_size 个元素
    → Python 自己释放数组
```

### 更合理的 C ABI 设计二：C++ 返回结果对象

```c
struct LlaisysTokenBuffer;

__export struct LlaisysTokenBuffer *llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens);

__export const int64_t *llaisysTokenBufferData(
    struct LlaisysTokenBuffer *buffer);

__export size_t llaisysTokenBufferSize(
    struct LlaisysTokenBuffer *buffer);

__export void llaisysTokenBufferDestroy(
    struct LlaisysTokenBuffer *buffer);
```

这种方式允许 C++ 管理 `std::vector<int64_t>`，但必须提供 data、size、destroy 三组 API。不能只返回一个裸指针。

### 不推荐的设计

```c
__export int64_t *llaisysQwen2ModelInfer(...);
```

因为它没有长度和释放协议。即使 Python ctypes 能把返回值声明成 `POINTER(c_int64)`，也无法安全知道数组边界，更无法判断该指针是否仍然有效。

---

## 9. 第三层影响：C API 头文件 `qwen2.h`

当前公共声明：

```c
__export int64_t llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken);

__export int64_t llaisysQwen2ModelStep(
    struct LlaisysQwen2Model *model,
    int64_t token_id);
```

如果采用“调用方提供输出缓冲区”的接口，理论上的新声明是：

```c
__export int llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens,
    int64_t *output_ids,
    size_t output_capacity,
    size_t *output_size);
```

然后可以删除或废弃：

```c
__export int64_t llaisysQwen2ModelStep(...);
```

---

## 10. 第四层影响：C API 桥接 `qwen2.cc`

当前桥接函数：

```cpp
int64_t llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {
    return model->model.infer(token_ids, ntoken);
}

int64_t llaisysQwen2ModelStep(
    struct LlaisysQwen2Model *model,
    int64_t token_id) {
    return model->model.step(token_id);
}
```

如果改为输出缓冲区接口，桥接层只负责传递新参数：

```cpp
int llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens,
    int64_t *output_ids,
    size_t output_capacity,
    size_t *output_size) {
    return model->model.infer(
        token_ids,
        ntoken,
        max_new_tokens,
        output_ids,
        output_capacity,
        output_size);
}
```

桥接层本身不应该决定：

- EOS 如何判断；
- 生成循环何时停止；
- 输出数组如何增长；
- logits 如何计算。

这些属于 C++ 模型实现。桥接层只是 C ABI 与 C++ 方法签名之间的适配器。

---

## 11. 第五层影响：C++ `qwen2.hpp`

当前声明：

```cpp
class Qwen2 {
public:
    Qwen2(const LlaisysQwen2Meta &meta,
          llaisysDeviceType_t device,
          int device_id);

    void loadWeight(const std::string &name,
                    const void *data);
    void reset();
    int64_t infer(const int64_t *token_ids,
                  size_t ntoken);
    int64_t step(int64_t token_id);

private:
    void forward(const int64_t *token_ids,
                 size_t ntoken);
    int64_t argmaxLogits(const tensor_t &logits) const;
};
```

思想实验中的声明可以是：

```cpp
class Qwen2 {
public:
    int infer(const int64_t *token_ids,
              size_t ntoken,
              size_t max_new_tokens,
              int64_t *output_ids,
              size_t output_capacity,
              size_t *output_size);

private:
    void forward(const int64_t *token_ids,
                 size_t ntoken);
    int64_t argmaxLogits(const tensor_t &logits) const;
};
```

此时 `step` 可以有两种处理方式：

1. 保留为内部辅助方法，供统一的 `infer` 循环调用；
2. 将其逻辑直接写进 `infer` 循环，删除独立的 `step`。

学习调用链时，第一种更容易观察：它只把 Python 侧的循环移动到 C++，不同时改变单 token decode 的模型逻辑。

---

## 12. 第六层影响：C++ `qwen2.cpp` 的控制流

当前 `infer` 和 `step`：

```cpp
int64_t Qwen2::infer(
    const int64_t *token_ids,
    size_t ntoken) {
    forward(token_ids, ntoken);
    return argmaxLogits(_last_logits);
}

int64_t Qwen2::step(int64_t token_id) {
    forward(&token_id, 1);
    return argmaxLogits(_last_logits);
}
```

当前 Python 负责循环；如果融合，循环将移动到 C++：

```cpp
int Qwen2::infer(
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens,
    int64_t *output_ids,
    size_t output_capacity,
    size_t *output_size) {
    const size_t required = ntoken + max_new_tokens;
    if (output_capacity < required) {
        return 1;
    }

    for (size_t i = 0; i < ntoken; i++) {
        output_ids[i] = token_ids[i];
    }

    forward(token_ids, ntoken);
    int64_t nxt = argmaxLogits(_last_logits);

    size_t produced = 0;
    while (produced < max_new_tokens) {
        output_ids[ntoken + produced] = nxt;
        produced++;

        if (nxt == _meta.end_token) {
            break;
        }

        nxt = step(nxt);
    }

    *output_size = ntoken + produced;
    return 0;
}
```

这段代码体现了真正的控制流迁移：

```text
原来：
Python 控制 while
    → 每轮调用一个 C API
        → C++ forward 一次

融合后：
Python 调用一次 C API
    → C++ 控制 while
        → C++ forward(prompt) 一次
        → C++ step(token) 多次
```

需要注意：这只是思想实验代码，真正实现前还需要决定：

- 输出是否包含原始 prompt；
- `max_new_tokens=0` 时的行为；
- EOS token 是否写入输出；
- `output_capacity` 不足时返回什么错误；
- `output_size` 是否允许为空；
- 失败时是否已经修改了部分输出；
- `step` 是否保留为内部方法。

---

# 第四部分：为什么“返回数组指针”不是完整设计

## 13. 数组返回值必须同时解决三个问题

如果 C++ 生成完整序列，直觉上可能会写：

```cpp
int64_t *Qwen2::infer(...);
```

但数组指针本身不包含长度和所有权信息。跨 Python/C++ 边界时至少要明确：

| 问题 | 必须回答 |
|---|---|
| 长度 | Python 应读取多少个 `int64_t`？ |
| 所有权 | 数组由 Python 分配，还是 C++ 分配？ |
| 生命周期 | C++ 函数返回后数组是否仍有效？ |
| 释放 | 如果 C++ 分配，Python 调用哪个 C 函数释放？ |
| 错误 | 生成失败时返回空指针、错误码还是异常？ |

`c_void_p` 只能解决“地址如何传递”，不能解决数组协议。

## 14. 推荐的输出缓冲区接口

最适合当前项目的学习型 ABI 是让调用方分配数组：

```c
__export int llaisysQwen2ModelInfer(
    struct LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken,
    size_t max_new_tokens,
    int64_t *output_ids,
    size_t output_capacity,
    size_t *output_size);
```

数据流为：

```text
Python 创建 ctypes int64 数组
    → 传 output_ids 指针给 C++
        → C++ 写入数组
            → C++ 写 output_size
                → Python 按 output_size 读取
```

这是因为最大输出长度是确定的：

```text
prompt 长度 + max_new_tokens
```

不需要 C++ 动态分配一个 Python 不知道如何释放的数组。

如果希望 C++ 返回 `std::vector<int64_t>`，则必须包装为 opaque result handle，并额外提供：

```c
const int64_t *llaisysTokenBufferData(...);
size_t llaisysTokenBufferSize(...);
void llaisysTokenBufferDestroy(...);
```

单独返回 `c_void_p` 或 `POINTER(c_int64)` 都是不完整的接口。

---

# 第五部分：完整影响文件清单

| 改造层 | 文件 | 思想实验中的变化 |
|---|---|---|
| 测试入口 | `test/test_infer.py` | 通常不需要改；仍调用 Python `model.generate` |
| Python 高层 | `python/llaisys/models/qwen2.py` | 删除 Python 侧 `Infer + while + Step`，改为一次完整 Infer 调用 |
| Python 名字导出 | `python/llaisys/models/__init__.py` | 通常不改；仍导出 `Qwen2` |
| ctypes 声明 | `python/llaisys/libllaisys/models/qwen2.py` | 修改 Infer 的 `argtypes/restype`，增加 max length、输出缓冲区等参数 |
| ctypes 名字导出 | `python/llaisys/libllaisys/models/__init__.py` | 通常不改；仍导出声明模块中的类和加载函数 |
| C API 合约 | `include/llaisys/models/qwen2.h` | 修改 Infer 声明，可能删除或保留 Step |
| C API 桥接 | `src/llaisys/models/qwen2.cc` | 增加参数并转发给 C++ `Qwen2::infer` |
| C++ 类声明 | `src/models/qwen2/qwen2.hpp` | 修改 `infer` 签名；决定 `step` 是否成为内部辅助函数 |
| C++ 类实现 | `src/models/qwen2/qwen2.cpp` | 将 Python 生成循环迁移到 C++，维护输出数组和终止条件 |
| 构建脚本 | `xmake.lua` | 若只修改现有文件，通常不改；若新增结果类型源文件，则需加入 target |
| 测试 | `test/test_infer.py` / 新测试 | 验证 token 序列、EOS、最大长度、输出长度和 ABI 调用正确 |


---

# 第六部分：这次思想实验真正暴露出的架构

## 15. Python 与 C++ 的职责边界

当前设计的职责是：

```text
Python 高层：
    文件读取
    参数转换
    生成循环
    Python list 管理

ctypes 层：
    动态库加载
    C 函数签名声明
    C struct 布局声明

C API 桥接：
    opaque handle 解包
    C 类型转 C++ 类型
    函数转发

C++ 模型：
    Tensor/权重所有权
    KV cache 状态
    forward、argmax、step
    模型内部控制流

底层 Tensor/Runtime：
    内存分配
    memcpy
    设备与算子执行
```

把 Infer 与 Step 融合，不只是修改一个函数，而是在改变：

```text
生成循环的控制权：Python → C++
输出序列的所有权：Python list → C/C++ buffer
终止条件的执行位置：Python while → C++ while
ABI 返回协议：单个 int64 → 数组 + 长度 + 所有权协议
```

## 16. 这类重构为什么适合作为学习方法

因为你必须沿着改动反向检查：

```text
Python generate
    → ctypes argtypes/restype
        → C 头文件声明
            → C bridge 参数转发
                → C++ header 方法签名
                    → C++ implementation 控制流
                        → forward / step / KV cache
                            → Tensor 与设备内存
```

任何一个环节漏改，都会产生不同类型的问题。这就是“用改动成本理解架构”：一个参数从 Python 传到 C++，需要经过多少文件，正好说明项目有多少层边界；一个返回值从标量变成数组，需要新增多少所有权协议，正好说明 ABI 设计的复杂度。

---

## 最终结论

把 `Infer` 和 `Step` 融合成一个完整生成接口，在**控制流层面是合理的思想实验**：可以观察 Python 的生成循环如何迁移到 C++，也能清楚暴露每一层动态库绑定的依赖关系。

但在**接口设计层面**，真正困难的不是多加一个 `max_new_tokens` 参数，而是返回数组：

```text
单 token 返回：int64_t
完整生成返回：至少需要 data pointer + length + ownership
```

所以不能只把返回类型改成 `c_void_p`。更完整的方案是：

1. Python 分配输出缓冲区，C++ 写入并返回实际长度；或
2. C++ 返回 opaque token-buffer handle，并提供 data、size、destroy API。

这次重构学习的核心收获是：

> 不要只追踪函数名；要追踪每个参数的表示方式、每个对象的所有权、每个循环的控制权，以及每次跨语言调用后的数据落点。

