#include "self_attention_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 计算单个 Query 向量与 Key 向量的点积得分
template <typename T>
__device__ __forceinline__ float qk_score(const T *q, const T *k,
                                          size_t q_pos, size_t qh,
                                          size_t kv_pos, size_t kvg,
                                          size_t n_head, size_t n_kv_head,
                                          size_t qk_head_dim, float scale) {
    float s = 0.0f;
    for (size_t f = 0; f < qk_head_dim; f++) {
        s += to_float(q[q_pos * n_head * qk_head_dim + qh * qk_head_dim + f]) *
             to_float(k[kv_pos * n_kv_head * qk_head_dim + kvg * qk_head_dim + f]);
    }
    return s * scale;
}

// Causal Self-Attention，支持 Grouped-Query Attention (GQA)
// 每个线程独立处理一个 (qh, q_pos) 行的整段注意力计算与加权输出
template <typename T>
__global__ void self_attention_kernel(T *attn_val, const T *q, const T *k, const T *v,
                                      float scale, size_t qlen, size_t kvlen,
                                      size_t n_head, size_t n_kv_head,
                                      size_t qk_head_dim, size_t v_head_dim) {
    const size_t members = n_head / n_kv_head;
    const size_t causal_offset = kvlen - qlen;
    const size_t total = qlen * n_head;

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; idx < total; idx += stride) {
        const size_t qh = idx % n_head;
        const size_t q_pos = idx / n_head;
        const size_t kvg = qh / members;
        const size_t visible_kv = causal_offset + q_pos + 1; // 因果下三角可见范围

        // Pass 1: 求解最大值 (Row Max) 与 Softmax 分母 (Row Sum)
        float row_max = -FLT_MAX;
        for (size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {
            const float s = qk_score(q, k, q_pos, qh, kv_pos, kvg,
                                     n_head, n_kv_head, qk_head_dim, scale);
            if (s > row_max) row_max = s;
        }
        float row_sum = 0.0f;
        for (size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {
            const float s = qk_score(q, k, q_pos, qh, kv_pos, kvg,
                                     n_head, n_kv_head, qk_head_dim, scale);
            row_sum += expf(s - row_max);
        }

        // Pass 2: 计算加权注意力向量输出
        for (size_t f = 0; f < v_head_dim; f++) {
            float sum = 0.0f;
            for (size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {
                const float s = qk_score(q, k, q_pos, qh, kv_pos, kvg,
                                         n_head, n_kv_head, qk_head_dim, scale);
                const float a = expf(s - row_max) / row_sum;
                sum += a * to_float(v[kv_pos * n_kv_head * v_head_dim + kvg * v_head_dim + f]);
            }
            attn_val[q_pos * n_head * v_head_dim + qh * v_head_dim + f] = from_float<T>(sum);
        }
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
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            scale, qlen, kvlen, n_head, n_kv_head, q_head_dim, kv_head_dim);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            scale, qlen, kvlen, n_head, n_kv_head, q_head_dim, kv_head_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<dim3(blocks), dim3(threads)>>>(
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