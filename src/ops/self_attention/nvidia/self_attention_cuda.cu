#include "self_attention_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 128;

// One block per (query_index, query_head). Mirrors the CPU kernel: per query head
// one stable-softmax pass over all key positions (causal mask + GQA head mapping),
// then a weighted sum over the value dimension. Masked positions are skipped
// explicitly (like the CPU kernel's skip of -inf entries), and the softmax max /
// denominator come from a block-wide reduction so every thread uses the same max.
template <typename T>
__global__ void self_attention_kernel(T *attn_val, const T *q, const T *k, const T *v,
                                      size_t query_length, size_t key_length,
                                      size_t query_heads, size_t key_heads,
                                      size_t head_dim, size_t value_dim, float scale) {
    const size_t heads_per_kv = query_heads / key_heads;
    const size_t query_index = blockIdx.x / query_heads;
    const size_t query_head = blockIdx.x % query_heads;
    const size_t key_head = query_head / heads_per_kv;
    const size_t query_offset = key_length - query_length;
    const size_t limit = query_offset + query_index; // highest allowed key index

    extern __shared__ float s_scores[];
    const T *query_vector = q + (query_index * query_heads + query_head) * head_dim;

    // Pass 1: score = (q . k) * scale, thread-local max.
    float local_max = -FLT_MAX;
    for (size_t key_index = threadIdx.x; key_index < key_length; key_index += blockDim.x) {
        if (key_index > limit) {
            s_scores[key_index] = -FLT_MAX;
            continue;
        }
        const T *key_vector = k + (key_index * key_heads + key_head) * head_dim;
        float score = 0.0f;
        for (size_t dim = 0; dim < head_dim; dim++) {
            score += llaisys::device::nvidia::to_float<T>(query_vector[dim])
                     * llaisys::device::nvidia::to_float<T>(key_vector[dim]);
        }
        score *= scale;
        s_scores[key_index] = score;
        local_max = fmaxf(local_max, score);
    }

    // Block-wide max.
    __shared__ float s_reduce[kThreads];
    s_reduce[threadIdx.x] = local_max;
    __syncthreads();
    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] = fmaxf(s_reduce[threadIdx.x], s_reduce[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float max_score = s_reduce[0];
    __syncthreads();

    // Pass 2: exp(score - max), thread-local sum of the denominator.
    float local_denominator = 0.0f;
    for (size_t key_index = threadIdx.x; key_index < key_length; key_index += blockDim.x) {
        if (key_index > limit) {
            continue;
        }
        s_scores[key_index] = expf(s_scores[key_index] - max_score);
        local_denominator += s_scores[key_index];
    }

    // Block-wide denominator.
    s_reduce[threadIdx.x] = local_denominator;
    __syncthreads();
    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv_denominator = s_reduce[0] == 0.0f ? 0.0f : 1.0f / s_reduce[0];
    __syncthreads();

    // Pass 3: weighted sum over the value dimension.
    T *output = attn_val + (query_index * query_heads + query_head) * value_dim;
    for (size_t value_index = threadIdx.x; value_index < value_dim; value_index += blockDim.x) {
        float result = 0.0f;
        for (size_t key_index = 0; key_index < key_length; key_index++) {
            if (key_index > limit) {
                continue;
            }
            const T *value_vector = v + (key_index * key_heads + key_head) * value_dim;
            result += s_scores[key_index] * inv_denominator
                      * llaisys::device::nvidia::to_float<T>(value_vector[value_index]);
        }
        output[value_index] = llaisys::device::nvidia::from_float<T>(result);
    }
}

template <typename T>
void launch_self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                           const std::byte *v, size_t query_length, size_t key_length,
                           size_t query_heads, size_t key_heads,
                           size_t head_dim, size_t value_dim, float scale) {
    const size_t blocks = query_length * query_heads;
    const size_t shared_bytes = key_length * sizeof(float);
    self_attention_kernel<T><<<blocks, kThreads, shared_bytes>>>(
        reinterpret_cast<T *>(attn_val), reinterpret_cast<const T *>(q),
        reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v),
        query_length, key_length, query_heads, key_heads, head_dim, value_dim, scale);
    llaisys::device::nvidia::check_cuda_launch("self_attention");
}
} // namespace

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t dtype,
                    size_t query_length, size_t key_length, size_t query_heads,
                    size_t key_heads, size_t head_dim, size_t value_dim, float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_self_attention<float>(attn_val, q, k, v, query_length, key_length,
                                            query_heads, key_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return launch_self_attention<llaisys::bf16_t>(attn_val, q, k, v, query_length, key_length,
                                                      query_heads, key_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_F16:
        return launch_self_attention<llaisys::fp16_t>(attn_val, q, k, v, query_length, key_length,
                                                      query_heads, key_heads, head_dim, value_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
