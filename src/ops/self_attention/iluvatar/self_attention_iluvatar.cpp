#include "self_attention_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

constexpr unsigned int BLOCK_SIZE = 256;

template <typename T>
__device__ float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float toFloat(__half value) {
    return __half2float(value);
}

template <>
__device__ float toFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ T fromFloat(float value) {
    return static_cast<T>(value);
}

template <>
__device__ __half fromFloat(float value) {
    return __float2half(value);
}

template <>
__device__ __nv_bfloat16 fromFloat(float value) {
    return __float2bfloat16(value);
}

template <typename T>
__global__ void selfAttentionKernel(
    T *out,
    const T *query,
    const T *key,
    const T *value,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale) {

    const size_t query_head_index =
        static_cast<size_t>(blockIdx.x);

    const size_t total_query_heads =
        query_len * num_heads;

    if (query_head_index >= total_query_heads) {
        return;
    }

    const size_t q_pos =
        query_head_index / num_heads;

    const size_t q_head =
        query_head_index % num_heads;

    const size_t heads_per_kv_head =
        num_heads / num_kv_heads;

    const size_t kv_head =
        q_head / heads_per_kv_head;

    // 当前 query 对应 KV 上下文末尾的 query_len 个位置。
    const size_t allowed_keys =
        kv_len - query_len + q_pos + 1;

    /*
     * shared_scores 保存当前 Query Head 的注意力分数。
     * reduction 用于 block 内最大值和求和归约。
     */
    extern __shared__ float shared_memory[];

    float *shared_scores = shared_memory;
    float *reduction = shared_memory + kv_len;

    float local_max = -CUDART_INF_F;

    // 计算 QK^T × scale。
    for (size_t k_pos = threadIdx.x;
         k_pos < allowed_keys;
         k_pos += blockDim.x) {

        float dot = 0.0f;

        const size_t query_base =
            (q_pos * num_heads + q_head) * query_dim;

        const size_t key_base =
            (k_pos * num_kv_heads + kv_head)
            * query_dim;

        for (size_t dim = 0;
             dim < query_dim;
             ++dim) {

            dot +=
                toFloat(query[query_base + dim])
                * toFloat(key[key_base + dim]);
        }

        const float score = dot * scale;

        shared_scores[k_pos] = score;
        local_max = fmaxf(local_max, score);
    }

    reduction[threadIdx.x] = local_max;

    __syncthreads();

    // 求当前注意力行的最大值。
    for (unsigned int offset = BLOCK_SIZE / 2;
         offset > 0;
         offset /= 2) {

        if (threadIdx.x < offset) {
            reduction[threadIdx.x] = fmaxf(
                reduction[threadIdx.x],
                reduction[threadIdx.x + offset]);
        }

        __syncthreads();
    }

    const float max_score = reduction[0];
    float local_exp_sum = 0.0f;

    // 减去最大值后计算指数。
    for (size_t k_pos = threadIdx.x;
         k_pos < allowed_keys;
         k_pos += blockDim.x) {

        const float exp_value =
            expf(shared_scores[k_pos] - max_score);

        shared_scores[k_pos] = exp_value;
        local_exp_sum += exp_value;
    }

    reduction[threadIdx.x] = local_exp_sum;

    __syncthreads();

    // 求 softmax 分母。
    for (unsigned int offset = BLOCK_SIZE / 2;
         offset > 0;
         offset /= 2) {

        if (threadIdx.x < offset) {
            reduction[threadIdx.x] +=
                reduction[threadIdx.x + offset];
        }

        __syncthreads();
    }

    const float exp_sum = reduction[0];

    // 计算 softmax(scores) × Value。
    for (size_t value_col = threadIdx.x;
         value_col < value_dim;
         value_col += blockDim.x) {

        float result = 0.0f;

        for (size_t k_pos = 0;
             k_pos < allowed_keys;
             ++k_pos) {

            const size_t value_index =
                (k_pos * num_kv_heads + kv_head)
                    * value_dim
                + value_col;

            const float probability =
                shared_scores[k_pos] / exp_sum;

            result +=
                probability
                * toFloat(value[value_index]);
        }

        const size_t output_index =
            (q_pos * num_heads + q_head)
                * value_dim
            + value_col;

        out[output_index] = fromFloat<T>(result);
    }
}

template <typename T>
void launchSelfAttention(
    std::byte *out,
    const std::byte *query,
    const std::byte *key,
    const std::byte *value,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale,
    llaisysStream_t stream) {

    const size_t total_query_heads =
        query_len * num_heads;

    if (total_query_heads == 0) {
        return;
    }

    // scores[kv_len] + reduction[BLOCK_SIZE]
    const size_t shared_memory_size =
        (kv_len + BLOCK_SIZE) * sizeof(float);

    selfAttentionKernel<T>
        <<<static_cast<unsigned int>(total_query_heads),
           BLOCK_SIZE,
           shared_memory_size,
           reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<T *>(out),
            reinterpret_cast<const T *>(query),
            reinterpret_cast<const T *>(key),
            reinterpret_cast<const T *>(value),
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void self_attention(
    std::byte *out,
    const std::byte *query,
    const std::byte *key,
    const std::byte *value,
    llaisysDataType_t type,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale,
    llaisysStream_t stream) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchSelfAttention<float>(
            out,
            query,
            key,
            value,
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale,
            stream);

    case LLAISYS_DTYPE_F16:
        return launchSelfAttention<__half>(
            out,
            query,
            key,
            value,
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale,
            stream);

    case LLAISYS_DTYPE_BF16:
        return launchSelfAttention<__nv_bfloat16>(
            out,
            query,
            key,
            value,
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale,
            stream);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar
