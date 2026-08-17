# Qwen2 推理与 KV Cache 实现报告

> 涉及文件：`src/llaisys/qwen2.cc`、`include/llaisys/models/qwen2.h`、`python/llaisys/models/qwen2.py`

## 1. 概述

本报告描述 LLAISYS 项目中 DeepSeek-R1-Distill-Qwen-1.5B（Qwen2 架构）模型的推理（Infer）与 KV Cache 实现。目标：

- 实现自回归生成：每次调用返回下一个 token（贪心 argmax 采样）
- 通过 KV Cache 避免重复计算历史 token 的 Key/Value，将 decode 阶段计算量从 O(seq²) 降到 O(seq)
- 输出与 PyTorch 参考实现逐 token 一致

模型关键参数（1.5B）：`nlayer=28, hs=1536, nh=12, nkvh=2, dh=128, di=8960, voc=151936`，采用 **GQA**（Grouped Query Attention，12 个 Q 头共享 2 个 KV 头）。


## 2. KV Cache 设计

### 2.1 存储结构

KV Cache 在 `llaisysQwen2ModelCreate` 时随模型一次性预分配，存入模型结构体：

```c
struct LlaisysQwen2Model{
    struct LlaisysQwen2Meta * meta_ptr;
    struct LlaisysQwen2Weights * weights_ptr;
    llaisysDeviceType_t device_type;
    int *device_ids;
    int ndevice;
    int kv_cache_size;   // 已缓存的 token 数
    llaisysTensor_t k_cache;  // [nlayer, maxseq, nkvh, dh]
    llaisysTensor_t v_cache;  // [nlayer, maxseq, nkvh, dh]
};
```
kv_cache只能在一次会话中重用，在会话开始时（ModelCreate函数）创建，在会话结束时销毁（ModelDestroy）。

kv_cache_size表示已经缓存的token 数。我们按照token所处的位置进行kv_cache索引，不会按照hidden向量进行精确匹配。

k_cache,v_cache形状说明：

- 第 0 维 `nlayer`：每层独立缓存，层循环内按层索引切片
- 第 1 维 `maxseq`：位置维，decode 时按 `[kv_prev, ntoken)` 追加写入
- 第 2、3 维 `nkvh, dh`：GQA 下 KV 头数（2）× 头维度（128）

1.5B 模型 bf16 下单个 cache 约 28×32768×2×128×2B ≈ 470MB，K/V 合计约 940MB。

### 2.2 零拷贝访问：cache_slot 与 cache_prefix

cache 不做独立的"写入 + 拷贝"，而是用 `tensorSlice` / `tensorView` 构造共享底层存储的视图，**算子直接读写到 cache 内部**：

```cpp
// 写入目标：第 l 层、位置 [start, end) 的槽位 → [end-start, kvdim] 2D
auto cache_slot = [&](llaisysTensor_t cache, size_t l, size_t start, size_t end) {
    llaisysTensor_t layer = tensorSlice(cache, 0, l, l + 1);   // [1, maxseq, nkvh, dh]
    llaisysTensor_t flat  = tensorView(layer, {maxseq, kvdim}, 2);  // [maxseq, nkvh*dh]
    return tensorSlice(flat, 0, start, end);                    // [end-start, kvdim]
};

// 读取输入：第 l 层、前 len 个位置 → [len, nkvh, dh] 3D
auto cache_prefix = [&](llaisysTensor_t cache, size_t l, size_t len) {
    llaisysTensor_t layer = tensorSlice(cache, 0, l, l + 1);
    llaisysTensor_t full  = tensorView(layer, {maxseq, nkvh, dh}, 3);
    return tensorSlice(full, 0, 0, len);                        // [len, nkvh, dh]
};
```

## 3. PD分离

当kv_cache_size为0时，认为是第一次推理，进入prefill流程，将所有token进行前向计算。
否则，用输入的ntoken-kv_cache_size，只对这个长度的token向量进行前向计算。
用 `qlen` 表示本次推理的seq长度：

```cpp
// 新序列更短 → 新会话，清空 cache 重来
if (ntoken <= model->kv_cache_size) model->kv_cache_size = 0;

size_t qlen  = ntoken - model->kv_cache_size;  // 本次新算的 token 数
size_t kvlen = ntoken;                          // attention 看到的完整 KV 长度
```

| 阶段 | `qlen` | `kvlen` | 行为 |
|---|---|---|---|
| Prefill（首次调用） | = ntoken | = ntoken | 全量计算所有 token 的 q/k/v 并写入 cache |
| Decode（后续调用） | = 1 | = 历史长度+1 | 只算最新 token 的 q/k/v，KV 从 cache 拼接 |

## 4. Infer 前向流程

![overview of LLM](image.png)


## 5. 内存管理

- **权重与 cache**：Create 预分配（`tensorCreate`），Destroy 递归释放全部句柄后 free 结构体
- **激活缓冲**：Infer 调用级生命周期——开头创建、层间复用、末尾 destroy，避免每层分配带来的设备内存分配开销
- **视图句柄**：`tensorSlice`/`tensorView` 每次产生新句柄，统一收集到 `tmps` 批量销毁，防止句柄泄漏

## 6. 验证结果


```
python test/test_infer.py --model /root/autodl-tmp/DeepSeek-R1-Distill-Qwen-1.5B --test
...
Contents:
<｜User｜>Who are you?<｜Assistant｜><think>
Greetings! I'm DeepSeek-R1, an artificial intelligence assistant created by DeepSeek. I'm at your service and would be delighted to assist you with any inquiries or tasks you may have.
</think>

Greetings! I'm DeepSeek-R1, an artificial intelligence assistant created by DeepSeek. I'm at your service and would be delighted to assist you with any inquiries or tasks you may have.


Time elapsed: 858.70s

Test passed!
```

