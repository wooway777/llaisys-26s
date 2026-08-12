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