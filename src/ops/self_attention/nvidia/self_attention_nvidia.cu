#include "self_attention_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void self_attention_kernel(const T *q, const T *k, const T *v, T *attn_val,
                                      size_t q_len, size_t kv_len, size_t n_heads, size_t n_kv_heads,
                                      size_t head_dim, size_t value_dim, float scale) {
    size_t group_size = n_heads / n_kv_heads;
    size_t past_len = kv_len - q_len;
    size_t block_id = blockIdx.x;
    size_t q_head = block_id % n_heads;
    size_t q_pos = block_id / n_heads;
    size_t kv_head = q_head / group_size;
    size_t valid_kv_len = past_len + q_pos + 1;
    const T *q_ptr = q + (q_pos * n_heads + q_head) * head_dim;

    extern __shared__ float scores[];
    size_t tid = threadIdx.x;

    for (size_t k_pos = tid; k_pos < valid_kv_len; k_pos += blockDim.x) {
        const T *k_ptr = k + (k_pos * n_kv_heads + kv_head) * head_dim;
        float s = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            s += Caster<T>::to(q_ptr[d]) * Caster<T>::to(k_ptr[d]);
        }
        scores[k_pos] = s * scale;
    }
    __syncthreads();

    float local_max = -FLT_MAX;
    for (size_t k_pos = tid; k_pos < valid_kv_len; k_pos += blockDim.x) {
        if (scores[k_pos] > local_max) {
            local_max = scores[k_pos];
        }
    }
    __shared__ float s_max[256];
    s_max[tid] = local_max;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }
    float max_score = s_max[0];

    float local_sum = 0.0f;
    for (size_t k_pos = tid; k_pos < valid_kv_len; k_pos += blockDim.x) {
        local_sum += expf(scores[k_pos] - max_score);
    }
    __shared__ float s_sum[256];
    s_sum[tid] = local_sum;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    float sum_exp = s_sum[0];

    for (size_t value_idx = tid; value_idx < value_dim; value_idx += blockDim.x) {
        float acc = 0.0f;
        for (size_t k_pos = 0; k_pos < valid_kv_len; ++k_pos) {
            float prob = expf(scores[k_pos] - max_score) / sum_exp;
            acc += prob * Caster<T>::to(v[(k_pos * n_kv_heads + kv_head) * value_dim + value_idx]);
        }
        attn_val[(q_pos * n_heads + q_head) * value_dim + value_idx] = Caster<T>::from(acc);
    }
}

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, size_t q_len, size_t kv_len, size_t n_heads, size_t n_kv_heads, size_t head_dim, size_t value_dim, float scale) {
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(q_len * n_heads);
    const size_t smem = kv_len * sizeof(float);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<blocks, threads, smem>>>(reinterpret_cast<const float *>(q),
                                                         reinterpret_cast<const float *>(k),
                                                         reinterpret_cast<const float *>(v),
                                                         reinterpret_cast<float *>(attn_val), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<blocks, threads, smem>>>(reinterpret_cast<const __nv_bfloat16 *>(q),
                                                         reinterpret_cast<const __nv_bfloat16 *>(k),
                                                         reinterpret_cast<const __nv_bfloat16 *>(v),
                                                         reinterpret_cast<__nv_bfloat16 *>(attn_val), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<blocks, threads, smem>>>(reinterpret_cast<const __half *>(q),
                                                         reinterpret_cast<const __half *>(k),
                                                         reinterpret_cast<const __half *>(v),
                                                         reinterpret_cast<__half *>(attn_val), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia self_attention");
    }
}

}
