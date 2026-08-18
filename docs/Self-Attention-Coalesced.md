### 核心概念与硬件机制解析

自注意力机制公式：
$$ \text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V $$

在 LLM 推理中，Shape 如下：
- $Q$（Query）: $[qlen, n\_head, d]$
- $K$（Key，带 KV Cache）: $[kvlen, n\_kv\_head, d]$（$kvlen \ge qlen$）
- $V$（Value，带 KV Cache）: $[kvlen, n\_kv\_head, dv]$
- $Y$（Output）: $[qlen, n\_head, dv]$


### 深入剖析：为什么单线程算一个 Head 会导致灾难性降速？

在 C++ 或 Python 里，矩阵通常表示为多维数组 `[seqlen, n_head, head_dim]`。
但在物理内存（DRAM）中，它只是一条长长的一维连续字节流。最内层维度 `head_dim` 的元素在物理上是挨在一起的。

假设我们采用 **Naive 映射：1 个线程独立负责计算 1 个 Query Head 的完整结果**。
假设相邻的线程处理相邻的 Head（即线程 0 处理 Head 0，线程 1 处理 Head 1...）。

在这个线程的内部，它会写一个循环来计算 $Q \cdot K^T$（点积）：
```cuda
// Naive 线程内的计算点积逻辑
float sum = 0;
for (int f = 0; f < head_dim; f++) {
    // 灾难发生在这里！
    sum += Q[q_pos, my_head_idx, f] * K[kv_pos, my_head_idx, f];
}
```

#### 灾难现场 1：非合并访存（Uncoalesced Memory Access）
看 CUDA 代码，绝不能只看“一个线程在干嘛”，必须看 **“一个 Warp（32 个线程）在同一瞬间干嘛”**。

在 `f = 0` 循环执行的**那一瞬间**（同一个时钟周期）：
- 线程 0 读取的是 `Q[q_pos, 0, 0]`（物理地址假设为 **0**）。
- 线程 1 读取的是 `Q[q_pos, 1, 0]`。由于跨了一个 Head，它的物理地址是 **$0 + \text{head\_dim}$**。
- 如果 `head_dim = 128`，那么线程 1 读取的物理地址是 **128**（以元素计）。
- 线程 2 读取的是物理地址 **256**...
- 线程 31 读取的是物理地址 **3968**。

**显存控制器的绝望**：
GPU 一次显存事务（Memory Transaction）只能读取一块连续的 128 Bytes（即 32 个 float，或 64 个 bf16）的数据块。
现在，这 32 个线程提出的 32 个内存地址，彼此之间间隔了整整 128 个元素！这 32 个地址像孤岛一样散落在显存里，根本不在同一个 Cache Line 中。
**结果**：显存控制器被迫发起 **32 次独立的显存读取事务**。每次读出 128 字节，却只有 2 字节（一个 bf16）被真正使用，浪费率高达 **98.4%**！这直接导致 GPU 的显存带宽被彻底打爆。

#### 灾难现场 2：寄存器溢出（Local Memory Spill）
在算完点积后，每个线程要面对 Softmax：
```cuda
// 单线程内部暂存得分
float scores[4096]; // kvlen 假设为 4096

// ... 算分写入 scores ...
// ... 找 max ...
// ... 求 exp sum ...
// ... 归一化 ...
```
1 个线程拥有多少个硬件寄存器？最多 255 个（32 位）。
你要它在一个线程里开一个 `float scores[4096]` 的数组？**寄存器瞬间爆炸**。
**编译器的无奈操作**：
当寄存器不够用时，CUDA 编译器会把这些局部变量**溢出（Spill）到 Local Memory** 中。
名字叫 Local Memory，但它**物理上存在于极慢的全局显存（Global Memory）里**！
**结果**：为了算一个 Softmax，这个线程对慢速显存又进行了数万次额外的隐藏读写。性能直接雪上加霜，彻底卡死。

---

### 破局：Warp-Parallel 协作优化

既然“各干各的”会导致地址错开和寄存器爆炸，那我们就**“群殴”**。
**新映射：1 个 Warp（32个线程）共同协作计算 1 个 Query Head。**

#### 优化 1：实现完美的合并访存（100% Coalesced Access）
计算 $Q \cdot K^T$ 时，我们改变循环策略。
不是一个线程循环遍历特征 $f$，而是 **32 个线程并行切分特征 $f$**。

在某一瞬间，32 个线程同时去读 $Q$ 和 $K$ 的特征维度（`head_dim`）：
- 线程 0 读取特征 `f = 0`。
- 线程 1 读取特征 `f = 1`。
- ...
- 线程 31 读取特征 `f = 31`。

**见证奇迹的时刻**：
这 32 个线程在同一时刻请求的内存地址是 `K[..., 0], K[..., 1] ... K[..., 31]`。
这 32 个地址在物理内存上是**完美紧挨着的**！
显存控制器收到请求，发现它们全在同一个 128 字节的连续块内，**只需发出 1 次显存读取事务**，就把 32 个线程需要的数据全部拿回来了！读取效率提升 32 倍！

由于每个线程只读到了部分特征，最后我们用硬件指令 `__shfl_down_sync`（Warp 内洗牌）在极快的寄存器层面把 32 个人的局部和加起来，得到完整的点积结果。

#### 优化 2：把 Local Memory 换成极速的 Shared Memory
算出了得分 $S_j$，不能存在单线程的局部数组里（会溢出）。
我们把它存到 **Shared Memory（共享内存）** 中：
```cuda
extern __shared__ float smem_buf[];
float *warp_scores = smem_buf + warp_id * kvlen;
```
- Shared Memory 是 GPU 的**片上 SRAM**，延迟只有几十个时钟周期（全局显存是几百周期），且容量大。
- 整个 Warp（32个线程）共享这块缓存，线程 0 算出的得分存进去，不仅不会引起寄存器溢出，做 Softmax 时读取速度也快若闪电。

#### 优化 3：$P \cdot V$ 阶段再次合并访存
算完 Softmax 概率 $P$ 后，要算输出 $Y = P \cdot V$。
同样，32 个线程不再按 $j$ (kvlen) 划分，而是沿**输出特征维度 `dv`** 划分（线程 0 算 `dv=0`，线程 1 算 `dv=1`）。
这样在读取 $V[j, \dots, dv]$ 时，32 个线程再次读取连续的 32 个地址。**第二轮合并访存达成**！


---
在数学公式上，步骤一（$Q \cdot K^T$）和步骤三（$P \cdot V$）都是矩阵乘法（更准确地说，对于单个 Query Head，它们都是**向量-矩阵乘法 GEMV**）。但在物理显存的连续性和输出形态上，它们有着本质的不同，这导致了 **Warp 在这这两步中的线程映射完全是倒过来的。**

为了讲透这个问题，我们要牢记物理显存的排布规则：**最内层维度（特征维度 $d$ 或 $dv$）在物理内存上是连续存放的，而序列维度（$seqlen$ 或 $kvlen$）在物理内存上是跳跃的。**

下面我们深度拆解这两步的区别。

---

### 步骤一：$Q \cdot K^T$ —— “横向切分，合力算一点”

**数学目标**：计算当前 Token 的 Query 向量（长度 $d$）与历史第 $j$ 个 Token 的 Key 向量（长度 $d$）的内积，**结果是一个标量得分 $S_j$**。

$$ S_j = \sum_{k=0}^{d-1} Q[k] \cdot K[j, k] $$

#### 线程映射：切分特征维度 $d$
* 此时外层有一个循环遍历序列 $j \in [0, visible\_kv)$。
* 在单次循环内，我们要计算一个标量 $S_j$。
* 我们让 **Warp 内的 32 个线程，去切分特征维度 $d$**。
  - 线程 0 算 $Q[0] \cdot K[j, 0]$
  - 线程 1 算 $Q[1] \cdot K[j, 1]$
  - ...
  - 线程 31 算 $Q[31] \cdot K[j, 31]$

#### 为什么这样设计？（两大收益）
1. **显存合并访存（Coalescing）满分**：同一瞬间，32 个线程读取 $K$ 的第 $j$ 行的 0~31 个元素。因为 $K$ 矩阵的特征维度是物理连续的，这触发了完美的 128-Byte 合并读取！
2. **必须使用 Warp 规约（`__shfl_down_sync`）**：算完乘法后，32 个线程各自手里拿的只是一部分特征的乘积。由于我们的目标是一个**标量和 $S_j$**，这 32 个人必须把手里的数加起来！所以我们调用了 `warp_reduce_sum`，经过 5 步洗牌，由线程 0 拿到最终的 $S_j$，并存入 Shared Memory。

---

### 步骤三：$P \cdot V$ —— “纵向遍历，各自为战”

**数学目标**：用刚才算出的概率 $P$（长度 $kvlen$），去对 $V$ 矩阵（$kvlen \times dv$）做行向量的加权求和，**结果是一个向量 $Y$（长度 $dv$）**。

$$ Y[v] = \sum_{j=0}^{kvlen-1} P[j] \cdot V[j, v] $$

#### 线程映射：切分输出特征维度 $dv$
* 此时，我们的目标不再是一个标量，而是一个长度为 $dv$ 的向量 $Y$。
* 我们让 **Warp 内的 32 个线程，去认领输出向量 $Y$ 的不同位置 $v$**。
  - 线程 0 认领 $Y[0]$，负责计算 $\sum P[j] \cdot V[j, 0]$
  - 线程 1 认领 $Y[1]$，负责计算 $\sum P[j] \cdot V[j, 1]$
  - ...
  - 线程 31 认领 $Y[31]$，负责计算 $\sum P[j] \cdot V[j, 31]$

#### 为什么这样设计？（两大收益）
1. **显存合并访存（Coalescing）再次满分**：在内部循环 $j$（遍历历史 Token）的每一次迭代中，同一瞬间，32 个线程会分别读取 $V[j, 0], V[j, 1] \dots V[j, 31]$。看！它们读取的又是 $V$ 矩阵同一行中连续的特征元素，**完美触发合并读取！**
2. **无需任何 Warp 规约（没有 `__shfl_down_sync`）**：因为线程 0 算的是 $Y[0]$，线程 1 算的是 $Y[1]$，它们**各自计算的是输出向量的不同分量，互不干扰**！当内部的 $j$ 循环结束后，每个线程的局部变量 `out_element` 就是最终结果，直接 `out_ptr[v_idx] = out_element` 写回显存即可，无需像步骤一那样去交换数据。

---

### 核心总结表（建议保存在脑海中）

| 维度对比 | 步骤一：$Q \cdot K^T$ (点积得分) | 步骤三：$P \cdot V$ (加权求和) |
| :--- | :--- | :--- |
| **数学操作** | Vector $\cdot$ Vector | Linear Combination of Vectors |
| **最终输出形态** | **1 个标量 ($S_j$)** | **1 个向量 ($Y$)** |
| **Warp 切分维度** | 切分**特征维 $d$** (横向) | 切分**输出特征维 $dv$** (横向) |
| **循环维度** | 外层循环 $j$ (Token 位置) | 内层循环 $j$ (Token 位置) |
| **合并访存 (Coalescing)** | 完美（同读 $K$ 的同一行连续元素） | 完美（同读 $V$ 的同一行连续元素） |
| **线程间通信 (Reduction)** | **必须！** 用 `__shfl_down_sync` 合并局部和 | **完全不需要！** 各算各的分量，直接写回 |




---

```cuda
#include "self_attention_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace llaisys::ops::nvidia {

/**
 * @brief Warp 级树状累加规约函数
 */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * @brief Warp-Parallel 优化的自注意力机制 (Causal Self-Attention) Kernel
 * 
 * 【硬件与线程映射】：
 * - 1 个 Warp (32 线程) 协作处理 1 个 Query 头 (q_pos, head_idx) 的全流程 Attention。
 * - BlockDim.x 设为 256（即每个 Block 包含 8 个 Warp，可同时并行计算 8 个 Attention 头）。
 * 
 * 【内存访问优化】：
 * 1. Q * K^T 阶段：32 个线程沿特征维度 d (128) 并行读取 K 阵，实现 100% 全局显存合并访问。
 * 2. Softmax 阶段：得分 S_j 写入动态 Shared Memory (片上 SRAM)，极速完成数值稳定 Softmax。
 * 3. P * V 阶段：32 个线程沿输出特征维度 dv 并行读取 V 阵，再次实现 100% 显存合并访问。
 */
template <typename T>
__global__ void self_attention_coalesced_kernel(
    T *attn_val,
    const T *q,
    const T *k,
    const T *v,
    float scale,
    size_t qlen,
    size_t kvlen,
    size_t n_head,
    size_t n_kv_head,
    size_t d,
    size_t dv) {

    // 动态 Shared Memory：每个 Warp 拥有独立的一块连续 float 数组用于暂存注意力得分 S_j
    extern __shared__ float smem_buf[];

    const int lane_id = threadIdx.x % 32;       // Warp 内线程编号 (0 ~ 31)
    const int warp_id = threadIdx.x / 32;       // Block 内 Warp 编号 (0 ~ 7)
    const int warps_per_block = blockDim.x / 32;

    // 当前 Warp 在 Shared Memory 中分配到的专属得分缓冲区
    float *warp_scores = smem_buf + warp_id * kvlen;

    // GQA (Grouped Query Attention) 映射：计算当前 Q 头对应的 KV 头索引
    const size_t group_size = n_head / n_kv_head;

    // 总任务数：Q 的 Token 数量 (qlen) * Q 头数量 (n_head)
    const size_t total_heads = qlen * n_head;

    // 当前 Warp 的全局逻辑编号
    const size_t global_warp_id = blockIdx.x * warps_per_block + warp_id;
    const size_t total_warps = gridDim.x * warps_per_block;

    // 跨步网格循环：每个 Warp 领取 1 个 Query 头 (q_pos, h)
    for (size_t head_task = global_warp_id; head_task < total_heads; head_task += total_warps) {
        const size_t q_pos = head_task / n_head;     // Q 的 Token 位置
        const size_t h = head_task % n_head;         // Q 的头索引
        const size_t h_kv = h / group_size;          // 对应的 KV 头索引

        // 因果掩码 (Causal Mask) 边界：当前 Token 能看到的最高 KV Cache 位置
        const size_t visible_kv = (kvlen - qlen) + q_pos + 1;

        // 定位当前 Q 头的起始指针：Q[q_pos, h, :]
        const T *q_ptr = q + (q_pos * n_head * d) + (h * d);

        // =========================================================================
        // 步骤一：Warp 协同计算 Q * K^T，合并访存读取 K 阵
        // =========================================================================
        for (size_t j = 0; j < visible_kv; j++) {
            // 定位当前 KV 位置的 K 向量：K[j, h_kv, :]
            const T *k_ptr = k + (j * n_kv_head * d) + (h_kv * d);

            // 32 个线程在特征维度 d 上并行点乘 (lane_id 负责 0, 32, 64, 96 ...)
            float partial_sum = 0.0f;
            for (size_t k_idx = lane_id; k_idx < d; k_idx += 32) {
                // lane_id = 0~31 访问连续内存地址，触发 128-Byte 合并读取
                partial_sum += to_float(q_ptr[k_idx]) * to_float(k_ptr[k_idx]);
            }

            // Warp 内树状规约求和
            float score = warp_reduce_sum(partial_sum) * scale;

            // 主线程 (lane_id == 0) 将标量得分写入片上 Shared Memory
            if (lane_id == 0) {
                warp_scores[j] = score;
            }
        }

        // 确保主线程写入 Shared Memory 的得分对当前 Warp 内所有线程可见
        __syncwarp();

        // =========================================================================
        // 步骤二：Softmax 归一化 (Softmax over S_j)
        // =========================================================================
        if (lane_id == 0) {
            // 1. 寻找最大值（数值稳定性）
            float max_score = -1e9f;
            for (size_t j = 0; j < visible_kv; j++) {
                if (warp_scores[j] > max_score) {
                    max_score = warp_scores[j];
                }
            }

            // 2. 求 Exp 和 Sum
            float sum_exp = 0.0f;
            for (size_t j = 0; j < visible_kv; j++) {
                float exp_val = expf(warp_scores[j] - max_score);
                warp_scores[j] = exp_val;
                sum_exp += exp_val;
            }

            // 3. 归一化为概率 P_j
            float inv_sum = 1.0f / sum_exp;
            for (size_t j = 0; j < visible_kv; j++) {
                warp_scores[j] *= inv_sum;
            }
        }

        // 确保 Softmax 后的概率 P_j 对整个 Warp 可见
        __syncwarp();

        // =========================================================================
        // 步骤三：加权和 P * V，合并访存读取 V 阵并写回输出
        // =========================================================================
        // 定位输出目标指针：attn_val[q_pos, h, :]
        T *out_ptr = attn_val + (q_pos * n_head * dv) + (h * dv);

        // 32 个线程并行计算输出特征维度 dv (lane_id 负责 v_idx = 0, 32, 64, 96 ...)
        for (size_t v_idx = lane_id; v_idx < dv; v_idx += 32) {
            float out_element = 0.0f;
            for (size_t j = 0; j < visible_kv; j++) {
                const float p_j = warp_scores[j];
                // 定位 V 向量：V[j, h_kv, v_idx]
                const T *v_ptr = v + (j * n_kv_head * dv) + (h_kv * dv);
                // lane_id = 0~31 访问 V 矩阵连续内存，完全合并访存
                out_element += p_j * to_float(v_ptr[v_idx]);
            }
            // 写入全局显存输出
            out_ptr[v_idx] = from_float<T>(out_element);
        }

        __syncwarp();
    }
}

void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    llaisysDataType_t dtype,
                    float scale,
                    size_t qlen,
                    size_t kvlen,
                    size_t n_head,
                    size_t n_kv_head,
                    size_t q_head_dim,
                    size_t kv_head_dim) {

    const size_t threads_per_block = 256;
    const size_t warps_per_block = threads_per_block / 32;
    const size_t total_heads = qlen * n_head;

    size_t blocks = (total_heads + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;

    // 动态计算每个 Block 所需的 Shared Memory 字节数：
    // 每个 Warp 需要 kvlen * sizeof(float) 字节暂存 Softmax 得分
    size_t shared_mem_bytes = warps_per_block * kvlen * sizeof(float);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        self_attention_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block), shared_mem_bytes>>>(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            scale, qlen, kvlen, n_head, n_kv_head, q_head_dim, kv_head_dim);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block), shared_mem_bytes>>>(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            scale, qlen, kvlen, n_head, n_kv_head, q_head_dim, kv_head_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block), shared_mem_bytes>>>(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            scale, qlen, kvlen, n_head, n_kv_head, q_head_dim, kv_head_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
```

[1/8] [========================100%] nsys-report-af41.nsys-rep
Failed to create '/data/llaisys/llaisys_profile.sqlite': File exists.
Use `--force-overwrite true` to overwrite existing files.
[2/8] [========================100%] nsys-report-24a6.sqlite
[3/8] Executing 'nvtx_sum' stats report

 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)   Style                    Range                 
 --------  ---------------  ---------  --------  --------  --------  --------  -----------  -------  ---------------------------------------
     90.6          1118984         64   17484.1   14021.5      9575    114430      14723.9  PushPop  CCCL:cub::DeviceScan::InclusiveSumByKey
      9.4           116773          1  116773.0  116773.0    116773    116773          0.0  PushPop  CCCL:cub::DeviceScan::InclusiveScan    

[4/8] Executing 'osrt_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)           Name         
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ----------------------
     42.7      10272911001        113    90910716.8   100134899.0        2804   258278453   33433514.9  poll                  
     21.4       5157860755       3622     1424036.7       26010.5        1162   500101149   26242424.9  pthread_cond_timedwait
     18.0       4324287134          1  4324287134.0  4324287134.0  4324287134  4324287134          0.0  sem_clockwait         
      8.5       2047573206        307     6669619.6     2333827.0        1052   162946831   11419553.6  pthread_rwlock_wrlock 
      3.2        777521675        241     3226231.0      854569.0       16035    87475060    7342317.5  sem_wait              
      2.0        479033587      10160       47149.0        2654.0        1262   220226443    3072454.5  munmap                
      1.3        311855467       1202      259447.1        9525.0        1002   143529383    4886207.9  pthread_mutex_lock    
      1.0        238901011       1904      125473.2       35766.0        1032    21788794     685465.4  ioctl                 
      0.9        205889769       6693       30762.0        3605.0        1001    27586220     601534.4  read                  
      0.3         78073851      18408        4241.3        4227.0        1162       75148       1576.7  stat64                
      0.2         48920974      18716        2613.9        2584.0        1112       39572        629.6  lstat64               
      0.1         32971641       6055        5445.4        5078.0        2173      130715       2665.3  open64                
      0.1         27307301        385       70928.1       58381.0       34665     4543900     228606.0  sleep                 
      0.1         25078062      11670        2148.9        2094.0        1032       15254        324.7  fstat64               
      0.1         16762096      10108        1658.3        1132.0        1001     1708508      17440.9  mmap64                
      0.0          7843504       3261        2405.2        1913.0        1001       26322       2425.3  pthread_cond_signal   
      0.0          3668399         34      107894.1       91258.5       34764      399996      69930.9  pthread_create        
      0.0          2897624         35       82789.3        1022.0        1001     2858229     482933.3  pread                 
      0.0           962697         11       87517.9       41855.0       27113      473822     130313.4  sem_timedwait         
      0.0           767536        107        7173.2        3786.0        2044       45992       8254.9  fopen                 
      0.0           446024        111        4018.2        1402.0        1111      105605      11215.0  mmap                  
      0.0           418234         12       34852.8       21273.0        1152       86576      35683.6  fgets                 
      0.0           327439         25       13097.6        9244.0        1713       47164      11870.1  futex                 
      0.0           207439         32        6482.5        4797.5        1852       24328       4990.2  fread                 
      0.0           199511         93        2145.3        1452.0        1061       11037       1880.4  fclose                
      0.0           198551         26        7636.6        5724.0        1122       23367       5952.5  write                 
      0.0           170558          4       42639.5       10321.5        9395      140520      65255.5  pthread_cond_wait     
      0.0           164227         16       10264.2        7071.5        2894       47294      10686.1  open                  
      0.0            99586          5       19917.2       20232.0       16967       22295       2100.6  waitpid               
      0.0            95880         14        6848.6        5693.5        3035       13771       3798.1  pipe2                 
      0.0            92987          8       11623.4       11468.0        1302       22526       9260.9  close_range           
      0.0            91624          5       18324.8        5879.0        2955       44890      19763.5  fwrite                
      0.0            52770         25        2110.8        1523.0        1042        7281       1656.5  fcntl                 
      0.0            47344          6        7890.7        3795.5        3275       17577       6723.0  fopen64               
      0.0            37488          2       18744.0       18744.0       13180       24308       7868.7  socket                
      0.0            24508          5        4901.6        3686.0        2173       11027       3497.3  statx                 
      0.0            24350         14        1739.3        1187.0        1002        3816        955.1  sigaction             
      0.0            23377          1       23377.0       23377.0       23377       23377          0.0  pthread_rwlock_rdlock 
      0.0            19161          4        4790.3        4362.0        3055        7382       2052.3  pthread_cond_broadcast
      0.0            17757          1       17757.0       17757.0       17757       17757          0.0  connect               
      0.0            17076          7        2439.4        1893.0        1242        3766       1071.6  dup2                  
      0.0            10715          3        3571.7        2894.0        1602        6219       2381.9  stat                  
      0.0            10085          3        3361.7        1712.0        1392        6981       3138.5  fflush                
      0.0             7181          1        7181.0        7181.0        7181        7181          0.0  lstat                 
      0.0             3756          1        3756.0        3756.0        3756        3756          0.0  bind                  
      0.0             3657          2        1828.5        1828.5        1513        2144        446.2  fstat                 
      0.0             3426          2        1713.0        1713.0        1443        1983        381.8  pthread_mutex_trylock 
      0.0             2745          1        2745.0        2745.0        2745        2745          0.0  mprotect              
      0.0             2634          2        1317.0        1317.0        1031        1603        404.5  fcntl64               
      0.0             1833          1        1833.0        1833.0        1833        1833          0.0  listen                
      0.0             1372          1        1372.0        1372.0        1372        1372          0.0  getc                  

[5/8] Executing 'cuda_api_sum' stats report

 Time (%)  Total Time (ns)  Num Calls   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                   Name                  
 --------  ---------------  ---------  -----------  -----------  ---------  ---------  -----------  ---------------------------------------
     51.8       2520955707        644    3914527.5     226134.5       3335  163736269    9214043.9  cudaMemcpyAsync                        
     18.7        907393087       4019     225775.8       3395.0       3034   88077044    2108390.5  cudaMemcpy                             
      9.7        472790838      51732       9139.2       3085.0       2333  161049658     729854.6  cudaLaunchKernel                       
      8.1        395588819         38   10410232.1    8837559.0      83541   67285812   12000983.9  cuLibraryLoadData                      
      8.1        392380197        446     879776.2      87091.5       1573  163332545    7927211.1  cudaMalloc                             
      2.5        122395674          1  122395674.0  122395674.0  122395674  122395674          0.0  cudaMemGetInfo                         
      0.7         32027774        413      77549.1      83471.0       1622    3121612     182338.3  cudaFree                               
      0.2          7624443        952       8008.9       3295.0       2614    4393906     142300.7  cudaLaunchKernelExC_v11060             
      0.1          3150730      38164         82.6         71.0         50       9205         75.8  cuKernelGetName                        
      0.1          2513414        412       6100.5       5033.0       1192      25561       3217.4  cudaStreamSynchronize                  
      0.0          1390349          1    1390349.0    1390349.0    1390349    1390349          0.0  cudaHostAlloc                          
      0.0          1244588        196       6349.9        170.0        120    1204418      86015.3  cuKernelGetFunction                    
      0.0           761590        196       3885.7       3500.5       2774      46573       3180.2  cuLaunchKernel                         
      0.0           674528        409       1649.2       1483.0        291      15534       1605.9  cudaStreamIsCapturing_v10000           
      0.0           593828        188       3158.7       2238.5        250       9865       2346.1  cudaMemsetAsync                        
      0.0           342316          1     342316.0     342316.0     342316     342316          0.0  cudaStreamCreate                       
      0.0           335765       1299        258.5        131.0         60       9786        386.2  cuGetProcAddress_v2                    
      0.0           258948         32       8092.1       7687.0       6641      25720       3277.1  cuLaunchKernelEx                       
      0.0           246161         82       3002.0       1517.5        481      14893       3608.4  cuLibraryGetKernel                     
      0.0           137625          2      68812.5      68812.5      46913      90712      30970.6  cuModuleLoadData                       
      0.0            66934          1      66934.0      66934.0      66934      66934          0.0  cudaFreeHost                           
      0.0            30934         64        483.3        335.5        150       1332        344.2  cudaStreamGetCaptureInfo_v3_v12030     
      0.0            25199          1      25199.0      25199.0      25199      25199          0.0  cudaStreamDestroy                      
      0.0            13902          5       2780.4       1913.0       1031       5038       2025.4  cuInit                                 
      0.0            13240          1      13240.0      13240.0      13240      13240          0.0  cudaMallocHost                         
      0.0             6570         18        365.0        220.5        190       2214        468.2  cudaEventCreateWithFlags               
      0.0             2425          4        606.3        140.5         70       2074        979.4  cuModuleGetLoadingMode                 
      0.0             1033          3        344.3        291.0        251        491        128.6  cudaGetDriverEntryPointByVersion_v12050
      0.0              981          2        490.5        490.5        490        491          0.7  cudaGetDeviceProperties_v2_v12000      

[6/8] Executing 'cuda_gpu_kern_sum' stats report

 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)                                                  Name                                                
 --------  ---------------  ---------  --------  --------  --------  --------  -----------  ----------------------------------------------------------------------------------------------------
     38.2        173279762       1824   94999.9   93857.0     93120    125120       4934.0  void llaisys::ops::nvidia::rms_norm_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, u…
     22.2        100669570       6304   15969.2    6336.0      5600   2475082      37711.1  void llaisys::ops::nvidia::linear_coalesced_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const…
     11.6         52396484       3504   14953.3   18848.0      4896    293985      27549.1  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __n…
     10.0         45115688        896   50352.3   49968.0     10784     82304      19071.9  void llaisys::ops::nvidia::self_attention_coalesced_kernel<llaisys::CustomBFloat16>(T1 *, const T1 …
      4.4         19826826        868   22842.0   22943.0     14079     24223        557.0  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, float, float, floa…
      1.2          5623731         32  175741.6  174720.5    172928    205504       5501.8  void llaisys::ops::nvidia::argmax_kernel<llaisys::CustomBFloat16>(long *, T1 *, const T1 *, unsigne…
      1.1          4798736       3641    1318.0    1408.0       992      2528        271.8  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      1.0          4719569        868    5437.3    5440.0      5344      5536         33.2  void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)64, (int)4, (…
      1.0          4635246       1736    2670.1    2656.0      2496      3104         98.2  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __n…
      0.8          3613386       1888    1913.9    1920.0      1056      2272        108.5  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.7          3317960       3528     940.5     928.0       864      1024         24.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, …
      0.7          2947690       1824    1616.1    1600.0      1536      2240        104.2  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<fl…
      0.6          2755405       2663    1034.7     992.0       928      1568         75.4  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10…
      0.6          2738571       1848    1481.9    1584.0      1152      1793        267.6  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigned int)2>,…
      0.5          2423431       1792    1352.4    1312.0      1280      1696         78.3  void llaisys::ops::nvidia::rope_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const long *, flo…
      0.5          2373225        196   12108.3    9984.0      2624     21696       7260.1  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(T1::Par…
      0.5          2194665       1792    1224.7    1504.0       800      2016        353.9  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.4          1972525       1824    1081.4    1088.0      1024      1248         27.1  void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::n…
      0.4          1713126       1824     939.2     928.0       896       992         18.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, st…
      0.4          1705066       1824     934.8     928.0       864      1152         19.8  void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIter…
      0.4          1695016       1888     897.8     896.0       800       992         23.3  void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::Te…
      0.4          1639170       1824     898.7     896.0       864      1120         18.1  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scala…
      0.4          1605224       1736     924.7     928.0       832      1408         53.6  void at::native::<unnamed>::CatArrayBatchedCopy_vectorized<at::native::<unnamed>::OpaqueType<(unsig…
      0.3          1481441         32   46295.0   46240.0     45856     47808        339.4  void at::native::<unnamed>::cunn_SoftMaxForward<(int)4, float, float, float, at::native::<unnamed>:…
      0.3          1437539       1792     802.2     800.0       768       960         23.8  void llaisys::ops::nvidia::add_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, unsign…
      0.3          1242565        896    1386.8    1376.0      1248      1440         29.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::<unnamed>::silu_kernel(at::Tenso…
      0.2          1008068        868    1161.4    1152.0      1120      1216         18.8  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, __nv_bfloat16, float, __nv_bfloat1…
      0.2           774336        896     864.2     864.0       832      1216         57.9  void llaisys::ops::nvidia::swiglu_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, uns…
      0.1           387523        128    3027.5    3040.0      2912      3136         52.7  at::native::mbtopk::computeDigitCumSum(short *, unsigned int *, unsigned int)                       
      0.1           232065        128    1813.0    1792.0      1696      2016         79.0  void at::native::mbtopk::computeBlockwiseWithinKCounts<unsigned int, float>(T1 *, short *, unsigned…
      0.0           197217        128    1540.8    1536.0      1504      1664         34.6  void at::native::mbtopk::computeBlockDigitCounts<float, unsigned int, unsigned int, (int)1>(at::cud…
      0.0           182848         28    6530.3    5920.0      5888      8128        924.1  void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)64, (int)4, (…
      0.0           149889         32    4684.0    4640.0      4608      5344        124.5  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::ArgMaxOps<…
      0.0           147394         64    2303.0    2304.0      2272      2464         29.6  void at_cuda_detail::cub::detail::scan_by_key::DeviceScanByKeyKernel<at_cuda_detail::cub::detail::s…
      0.0           121121         32    3785.0    3776.0      3712      4448        126.5  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MinMaxOps<…
      0.0           112192         32    3506.0    3488.0      3456      3680         45.2  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapp…
      0.0            99136         64    1549.0    1536.0      1472      1856         51.5  void at::native::_assert_async_cuda_kernel<bool>(const T1 *, at::native::Msg)                       
      0.0            96192         96    1002.0     976.0       864      1536        117.8  void at::native::<unnamed>::CatArrayBatchedCopy_alignedK_contig<at::native::<unnamed>::OpaqueType<(…
      0.0            94432         56    1686.3    1680.0      1504      1888        162.4  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0            84928         32    2654.0    2752.0      2336      2976        184.4  void at::native::mbtopk::gatherTopK<float, unsigned int, (int)1>(at::cuda::detail::TensorInfo<const…
      0.0            73344         99     740.8     736.0       704       800         16.1  void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<bool>, std::array<ch…
      0.0            72000         56    1285.7    1280.0      1184      1536         64.6  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, __nv_bfloat16, __nv_bfloat16, float, __nv…
      0.0            65216         32    2038.0    2048.0      1984      2144         29.8  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0            64320         66     974.5     960.0       928      1152         28.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::bitwise_not_kernel_cuda(at::Tens…
      0.0            61472         65     945.7     928.0       896      1152         33.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<long, long, bool, …
      0.0            61184         64     956.0     960.0       928       992         20.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0            60960         64     952.5     960.0       928       992         17.8  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::compare_scalar_kernel<float…
      0.0            60161         32    1880.0    1856.0      1824      2240         68.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, floa…
      0.0            59520         64     930.0     928.0       896      1120         35.5  void at::native::vectorized_elementwise_kernel<(int)2, at::native::BinaryFunctor<long, long, long, …
      0.0            57504         32    1797.0    1792.0      1760      1824         18.4  void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::nat…
      0.0            54208         64     847.0     848.0       800       896         22.8  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, floa…
      0.0            49920         32    1560.0    1376.0      1152      6272        874.4  void at::native::<unnamed>::indexSelectSmallIndex<c10::BFloat16, long, unsigned int, (int)2, (int)2…
      0.0            48448         32    1514.0    1504.0      1440      1696         43.3  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<long, at::native::func_wrappe…
      0.0            45952         49     937.8     928.0       896      1248         58.5  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctor_add<long>, std::arra…
      0.0            45601         32    1425.0    1424.5      1408      1472         18.1  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<long, at::native::func_wrappe…
      0.0            44832         64     700.5     704.0       672       736         14.1  void at_cuda_detail::cub::detail::scan_by_key::DeviceScanByKeyInitKernel<at_cuda_detail::cub::Reduc…
      0.0            44288         32    1384.0    1344.0      1312      1856        133.1  void llaisys::ops::nvidia::embedding_kernel<llaisys::CustomBFloat16>(T1 *, const long *, const T1 *…
      0.0            41152         32    1286.0    1280.0      1248      1344         20.6  void at::native::vectorized_elementwise_kernel<(int)4, at::native::sin_kernel_cuda(at::TensorIterat…
      0.0            41056         32    1283.0    1280.0      1248      1344         20.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::cos_kernel_cuda(at::TensorIterat…
      0.0            38784         28    1385.1    1376.0      1376      1408         14.7  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, __nv_bfloat16, __nv_bfloat16, float, __nv…
      0.0            37153         32    1161.0    1152.0      1152      1184         14.6  void at::native::mbtopk::computeBlockwiseKthCounts<unsigned int>(T1 *, short *, unsigned int, unsig…
      0.0            37120         32    1160.0    1152.0      1152      1184         14.1  void at::native::unrolled_elementwise_kernel<at::native::BinaryFunctor<long, long, long, at::native…
      0.0            34688         33    1051.2    1056.0       960      1216         48.1  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.0            32032         32    1001.0    1008.0       928      1056         29.6  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.0            31776         32     993.0     992.0       960      1152         34.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0            31553         33     956.2     960.0       928       992         15.5  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctorOnSelf_add<long>, std…
      0.0            31072         32     971.0     960.0       928       992         17.5  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctorOnOther_add<long>, st…
      0.0            30784         32     962.0     960.0       928       992         18.1  void at::native::vectorized_elementwise_kernel<(int)4, at::native::<unnamed>::masked_fill_kernel(at…
      0.0            30112         32     941.0     944.0       896       960         21.3  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, bool…
      0.0            29024         31     936.3     928.0       896       960         21.8  void at::native::<unnamed>::CatArrayBatchedCopy_vectorized<at::native::<unnamed>::OpaqueType<(unsig…
      0.0            25472         32     796.0     768.0       768      1056         62.3  _bmm_outer_product_kernel                                                                           
      0.0            25248         34     742.6     736.0       704       768         17.2  void at::native::vectorized_elementwise_kernel<(int)2, at::native::FillFunctor<long>, std::array<ch…
      0.0            22272         32     696.0     704.0       672       736         19.9  void <unnamed>::elementwise_kernel_with_index<int, at::native::arange_cuda_out(const c10::Scalar &,…
      0.0            22144         32     692.0     704.0       672       768         21.1  void at::native::mbtopk::fill<unsigned int, unsigned int>(T1 *, T1, T2)                             
      0.0            13984         16     874.0     864.0       832       928         25.4  void at::native::unrolled_elementwise_kernel<at::native::CUDAFunctor_add<long>, std::array<char *, …
      0.0            13824         16     864.0     864.0       832      1056         54.8  void at::native::unrolled_elementwise_kernel<at::native::BinaryFunctor<long, long, bool, at::native…
      0.0             9824         10     982.4     960.0       960      1184         70.8  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<long, long, bool, …
      0.0             7424          8     928.0     928.0       896       960         17.1  void at::native::vectorized_elementwise_kernel<(int)2, at::native::BinaryFunctor<long, long, bool, …
      0.0             3360          2    1680.0    1680.0      1376      1984        429.9  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<bool, at::native::func_wrappe…
      0.0             2560          2    1280.0    1280.0      1248      1312         45.3  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::…
      0.0             2144          2    1072.0    1072.0       960      1184        158.4  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0             1408          1    1408.0    1408.0      1408      1408          0.0  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigned int)4>,…
      0.0             1408          1    1408.0    1408.0      1408      1408          0.0  void at_cuda_detail::cub::detail::scan::DeviceScanKernel<at_cuda_detail::cub::detail::scan::policy_…
      0.0             1216          1    1216.0    1216.0      1216      1216          0.0  void at::native::vectorized_elementwise_kernel<(int)2, at::native::<unnamed>::masked_fill_kernel(at…
      0.0             1152          1    1152.0    1152.0      1152      1152          0.0  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::compare_scalar_kernel<long>…
      0.0             1088          1    1088.0    1088.0      1088      1088          0.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0              704          1     704.0     704.0       704       704          0.0  void at_cuda_detail::cub::detail::scan::DeviceScanInitKernel<at_cuda_detail::cub::ScanTileState<lon…

[7/8] Executing 'cuda_gpu_mem_time_sum' stats report

 Time (%)  Total Time (ns)  Count  Avg (ns)   Med (ns)  Min (ns)  Max (ns)  StdDev (ns)            Operation           
 --------  ---------------  -----  ---------  --------  --------  --------  -----------  ------------------------------
     99.8       1355462149    747  1814541.0   14752.0       224  87839434    6367825.0  [CUDA memcpy Host-to-Device]  
      0.2          3033903   3816      795.0     800.0       736      1120         33.7  [CUDA memcpy Device-to-Device]
      0.0            65985    160      412.4     320.0       256       800        173.1  [CUDA memset]                 
      0.0            44256    100      442.6     352.0       320      1184        155.3  [CUDA memcpy Device-to-Host]  

[8/8] Executing 'cuda_gpu_mem_size_sum' stats report

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)            Operation           
 ----------  -----  --------  --------  --------  --------  -----------  ------------------------------
   7108.353    747     9.516     0.786     0.000   466.747       35.376  [CUDA memcpy Host-to-Device]  
     27.477   3816     0.007     0.001     0.000     0.608        0.055  [CUDA memcpy Device-to-Device]
      0.052    160     0.000     0.000     0.000     0.001        0.000  [CUDA memset]                 
      0.001    100     0.000     0.000     0.000     0.000        0.000  [CUDA memcpy Device-to-Host]  