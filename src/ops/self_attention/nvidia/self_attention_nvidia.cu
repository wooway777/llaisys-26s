#include "self_attention_nvidia.cuh"

#include "../../../device/nvidia/cuda_utils.cuh"
#include "../../../utils.hpp"

#include <cmath>

namespace {

template <typename T>
__global__ void selfAttentionKernel(
    T *attn_val,
    const T *q,
    const T *k,
    const T *v,
    size_t q_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale) {
    extern __shared__ float workspace[];
    float *scores = workspace;
    float *reduction = scores + kv_len;

    const size_t query_head = blockIdx.x;
    const size_t query_index = query_head / num_heads;
    const size_t head = query_head % num_heads;
    const size_t heads_per_kv = num_heads / num_kv_heads;
    const size_t kv_head = head / heads_per_kv;
    const size_t past_len = kv_len - q_len;
    const size_t allowed_kv = past_len + query_index + 1;
    const size_t q_base = query_head * qk_dim;

    float local_max = -INFINITY;
    for (size_t key_index = threadIdx.x;
         key_index < allowed_kv;
         key_index += blockDim.x) {
        const size_t k_base = (key_index * num_kv_heads + kv_head) * qk_dim;
        float dot = 0.0f;
        for (size_t dim = 0; dim < qk_dim; ++dim) {
            dot += llaisys::device::nvidia::toFloat(q[q_base + dim])
                 * llaisys::device::nvidia::toFloat(k[k_base + dim]);
        }
        const float score = dot * scale;
        scores[key_index] = score;
        local_max = fmaxf(local_max, score);
    }

    reduction[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }
    const float max_score = reduction[0];

    float local_sum = 0.0f;
    for (size_t key_index = threadIdx.x;
         key_index < allowed_kv;
         key_index += blockDim.x) {
        const float exp_value = expf(scores[key_index] - max_score);
        scores[key_index] = exp_value;
        local_sum += exp_value;
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            reduction[threadIdx.x] += reduction[threadIdx.x + offset];
        }
        __syncthreads();
    }
    const float inv_exp_sum = 1.0f / reduction[0];

    for (size_t value_index = threadIdx.x;
         value_index < value_dim;
         value_index += blockDim.x) {
        float result = 0.0f;
        for (size_t key_index = 0; key_index < allowed_kv; ++key_index) {
            const size_t v_offset = (key_index * num_kv_heads + kv_head) * value_dim + value_index;
            result += scores[key_index]
                    * llaisys::device::nvidia::toFloat(v[v_offset]);
        }
        const size_t out_offset = query_head * value_dim + value_index;
        attn_val[out_offset] = llaisys::device::nvidia::fromFloat<T>(result * inv_exp_sum);
    }
}

template <typename T>
void launchSelfAttention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    size_t q_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale,
    cudaStream_t stream) {
    constexpr unsigned int threads = 256;
    const size_t shared_bytes = (kv_len + threads) * sizeof(float);
    const auto blocks = static_cast<unsigned int>(q_len * num_heads);
    selfAttentionKernel<<<blocks, threads, shared_bytes, stream>>>(
        reinterpret_cast<T *>(attn_val),
        reinterpret_cast<const T *>(q),
        reinterpret_cast<const T *>(k),
        reinterpret_cast<const T *>(v),
        q_len,
        kv_len,
        num_heads,
        num_kv_heads,
        qk_dim,
        value_dim,
        scale);
    llaisys::device::nvidia::checkCuda(
        cudaGetLastError(), "Self-attention kernel launch failed");
}

} // namespace

namespace llaisys::ops::nvidia {

void selfAttention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t type,
    size_t q_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale,
    llaisysStream_t stream) {
    const cudaStream_t cuda_stream = device::nvidia::toCudaStream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchSelfAttention<float>(
            attn_val, q, k, v, q_len, kv_len, num_heads, num_kv_heads,
            qk_dim, value_dim, scale, cuda_stream);
    case LLAISYS_DTYPE_F16:
        return launchSelfAttention<__half>(
            attn_val, q, k, v, q_len, kv_len, num_heads, num_kv_heads,
            qk_dim, value_dim, scale, cuda_stream);
    case LLAISYS_DTYPE_BF16:
        return launchSelfAttention<__nv_bfloat16>(
            attn_val, q, k, v, q_len, kv_len, num_heads, num_kv_heads,
            qk_dim, value_dim, scale, cuda_stream);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
