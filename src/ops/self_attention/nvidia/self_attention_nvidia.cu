#include "self_attention_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cmath>

template <typename T>
__global__ void self_attention_kernel(T *out, const T *q, const T *k, const T *v, size_t qlen, size_t kvlen, size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * n_heads;
    if (idx >= total) {
        return;
    }

    size_t qi = idx / n_heads;
    size_t head = idx % n_heads;
    size_t group_size = n_heads / n_kv_heads;
    size_t kv_head = head / group_size;
    size_t max_kv_pos = kvlen - qlen + qi;

    float max_score = -INFINITY;
    for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
        float dot = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            float q_val = llaisys::ops::nvidia::to_float(q[(qi * n_heads + head) * head_dim + d]);
            float k_val = llaisys::ops::nvidia::to_float(k[(ki * n_kv_heads + kv_head) * head_dim + d]);
            dot += q_val * k_val;
        }
        max_score = fmaxf(max_score, dot * scale);
    }

    float exp_sum = 0.0f;
    for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
        float dot = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            float q_val = llaisys::ops::nvidia::to_float(q[(qi * n_heads + head) * head_dim + d]);
            float k_val = llaisys::ops::nvidia::to_float(k[(ki * n_kv_heads + kv_head) * head_dim + d]);
            dot += q_val * k_val;
        }
        exp_sum += expf(dot * scale - max_score);
    }

    for (size_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
            float dot = 0.0f;
            for (size_t inner = 0; inner < head_dim; ++inner) {
                float q_val = llaisys::ops::nvidia::to_float(q[(qi * n_heads + head) * head_dim + inner]);
                float k_val = llaisys::ops::nvidia::to_float(k[(ki * n_kv_heads + kv_head) * head_dim + inner]);
                dot += q_val * k_val;
            }
            float prob = expf(dot * scale - max_score) / exp_sum;
            float v_val = llaisys::ops::nvidia::to_float(v[(ki * n_kv_heads + kv_head) * head_dim + d]);
            acc += prob * v_val;
        }
        out[(qi * n_heads + head) * head_dim + d] = llaisys::ops::nvidia::from_float<T>(acc);
    }
}

template <typename T>
void launch_self_attention(T *out, const T *q, const T *k, const T *v, size_t qlen, size_t kvlen, size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale) {
    constexpr int block = 128;
    size_t total = qlen * n_heads;
    int grid = static_cast<int>((total + block - 1) / block);
    self_attention_kernel<<<grid, block>>>(out, q, k, v, qlen, kvlen, n_heads, n_kv_heads, head_dim, scale);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void self_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, size_t qlen, size_t kvlen, size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_self_attention(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(q), reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), qlen, kvlen, n_heads, n_kv_heads, head_dim, scale);
    case LLAISYS_DTYPE_F16:
        return launch_self_attention(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(q), reinterpret_cast<const __half *>(k), reinterpret_cast<const __half *>(v), qlen, kvlen, n_heads, n_kv_heads, head_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return launch_self_attention(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(q), reinterpret_cast<const __nv_bfloat16 *>(k), reinterpret_cast<const __nv_bfloat16 *>(v), qlen, kvlen, n_heads, n_kv_heads, head_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
