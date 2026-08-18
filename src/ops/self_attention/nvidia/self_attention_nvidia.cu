#include "self_attention_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void self_attention_kernel(T *out, const T *q, const T *k, const T *v,
                                      size_t q_len, size_t kv_len, size_t n_heads, size_t kv_heads,
                                      size_t head_dim, size_t value_dim, float scale) {
    const size_t output_vector = blockIdx.x;
    const size_t query_index = output_vector / n_heads;
    const size_t query_head = output_vector % n_heads;
    if (query_index >= q_len) return;
    const size_t cache_len = kv_len - q_len;
    const size_t visible_kv_len = cache_len + query_index + 1;
    const size_t queries_per_kv_head = n_heads / kv_heads;
    const size_t kv_head = query_head / queries_per_kv_head;
    const T *q_ptr = q + (query_index * n_heads + query_head) * head_dim;
    extern __shared__ float scores[];

    float max_score = -INFINITY;
    for (size_t key_index = threadIdx.x; key_index < visible_kv_len; key_index += blockDim.x) {
        const T *k_ptr = k + (key_index * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (size_t dim = 0; dim < head_dim; ++dim)
            dot += llaisys::ops::nvidia::detail::to_float(q_ptr[dim]) * llaisys::ops::nvidia::detail::to_float(k_ptr[dim]);
        scores[key_index] = dot * scale;
        max_score = fmaxf(max_score, scores[key_index]);
    }
    __shared__ float max_values[256];
    max_values[threadIdx.x] = max_score;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) max_values[threadIdx.x] = fmaxf(max_values[threadIdx.x], max_values[threadIdx.x + stride]);
        __syncthreads();
    }
    const float row_max = max_values[0];
    float local_sum = 0.0f;
    for (size_t key_index = threadIdx.x; key_index < visible_kv_len; key_index += blockDim.x) {
        scores[key_index] = expf(scores[key_index] - row_max);
        local_sum += scores[key_index];
    }
    __shared__ float sums[256];
    sums[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    const float total = sums[0];
    T *out_ptr = out + (query_index * n_heads + query_head) * value_dim;
    for (size_t value_index = threadIdx.x; value_index < value_dim; value_index += blockDim.x) {
        float result = 0.0f;
        for (size_t key_index = 0; key_index < visible_kv_len; ++key_index) {
            const T *v_ptr = v + (key_index * kv_heads + kv_head) * value_dim;
            result += scores[key_index] / total * llaisys::ops::nvidia::detail::to_float(v_ptr[value_index]);
        }
        out_ptr[value_index] = llaisys::ops::nvidia::detail::from_float<T>(result);
    }
}

template <typename T>
void launch(T *out, const T *q, const T *k, const T *v, size_t q_len, size_t kv_len, size_t n_heads,
            size_t kv_heads, size_t head_dim, size_t value_dim, float scale) {
    constexpr int threads = 256;
    self_attention_kernel<<<static_cast<unsigned int>(q_len * n_heads), threads, kv_len * sizeof(float)>>>(
        out, q, k, v, q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale);
}
} // namespace

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t dtype, size_t q_len, size_t kv_len, size_t n_heads, size_t kv_heads,
                    size_t head_dim, size_t value_dim, float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q), reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(attn_val), reinterpret_cast<const __half *>(q), reinterpret_cast<const __half *>(k), reinterpret_cast<const __half *>(v), q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(attn_val), reinterpret_cast<const __nv_bfloat16 *>(q), reinterpret_cast<const __nv_bfloat16 *>(k), reinterpret_cast<const __nv_bfloat16 *>(v), q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("self_attention kernel launch");
}
} // namespace llaisys::ops::nvidia
