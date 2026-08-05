#include "self_attention_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

// 每个 (query_pos, head) 一个 block。
// 与 CPU 实现语义一致：causal mask（key 只到 cached_len + query_pos）、
// GQA（kv_head = head / ratio）、softmax 减 max、scale 乘在 QK^T 上。
template <typename T>
__global__ void self_attention_kernel(
    T *attn_val, const T *q, const T *k, const T *v,
    size_t query_len, size_t total_len, size_t num_heads, size_t num_kv_heads,
    size_t head_dim, size_t value_dim, float scale) {

    const size_t qh = blockIdx.x;
    const size_t query_pos = qh / num_heads;
    const size_t head = qh % num_heads;
    const size_t tid = threadIdx.x;
    const size_t nthreads = blockDim.x;

    const size_t heads_per_kv = num_heads / num_kv_heads;
    const size_t kv_head = head / heads_per_kv;
    const size_t cached_len = total_len - query_len;
    const size_t last_key_pos = cached_len + query_pos;

    const T *query = q + (query_pos * num_heads + head) * head_dim;

    // pass 1: max score
    float max_score = -CUDART_INF_F;
    for (size_t key_pos = tid; key_pos <= last_key_pos; key_pos += nthreads) {
        const T *key = k + (key_pos * num_kv_heads + kv_head) * head_dim;
        float s = 0.0f;
        for (size_t d = 0; d < head_dim; ++d)
            s += llaisys::ops::nvidia::to_float(query[d]) * llaisys::ops::nvidia::to_float(key[d]);
        s *= scale;
        max_score = fmaxf(max_score, s);
    }
    __shared__ float smax[256];
    smax[tid] = max_score;
    __syncthreads();
    for (size_t s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s)
            smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float m = smax[0];

    // pass 2: exp sum
    float exp_sum = 0.0f;
    for (size_t key_pos = tid; key_pos <= last_key_pos; key_pos += nthreads) {
        const T *key = k + (key_pos * num_kv_heads + kv_head) * head_dim;
        float s = 0.0f;
        for (size_t d = 0; d < head_dim; ++d)
            s += llaisys::ops::nvidia::to_float(query[d]) * llaisys::ops::nvidia::to_float(key[d]);
        s *= scale;
        exp_sum += expf(s - m);
    }
    __shared__ float ssum[256];
    ssum[tid] = exp_sum;
    __syncthreads();
    for (size_t s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s)
            ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / ssum[0];

    // pass 3: 加权输出（每线程负责 value_dim 中的部分 dim）
    T *result = attn_val + (query_pos * num_heads + head) * value_dim;
    for (size_t dim = tid; dim < value_dim; dim += nthreads) {
        float acc = 0.0f;
        for (size_t key_pos = 0; key_pos <= last_key_pos; ++key_pos) {
            const T *key = k + (key_pos * num_kv_heads + kv_head) * head_dim;
            float s = 0.0f;
            for (size_t d = 0; d < head_dim; ++d)
                s += llaisys::ops::nvidia::to_float(query[d]) * llaisys::ops::nvidia::to_float(key[d]);
            s *= scale;
            const float prob = expf(s - m) * inv_sum;
            const T *value = v + (key_pos * num_kv_heads + kv_head) * value_dim;
            acc += prob * llaisys::ops::nvidia::to_float(value[dim]);
        }
        result[dim] = llaisys::ops::nvidia::from_float<T>(acc);
    }
}

namespace llaisys::ops::nvidia {

void self_attention(
    std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
    llaisysDataType_t type, size_t query_len, size_t total_len, size_t num_heads,
    size_t num_kv_heads, size_t head_dim, size_t value_dim, float scale) {

    const size_t block = 256;
    const size_t grid = query_len * num_heads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<grid, block>>>(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            query_len, total_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
        return;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<grid, block>>>(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            query_len, total_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
        return;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<grid, block>>>(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            query_len, total_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
