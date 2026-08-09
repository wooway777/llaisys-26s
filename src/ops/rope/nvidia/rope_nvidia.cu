#include "rope_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <stdexcept>

namespace llaisys::ops::nvidia {

namespace {

}

template <typename T>
__global__ void rope_kernel(const T *input, const int64_t *pos_ids, T *out, size_t seq_len, size_t n_heads, size_t head_dim, double theta) {
    const size_t half_dim = head_dim / 2;
    const size_t total = seq_len * n_heads * half_dim;
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < total) {
        size_t j = p % half_dim;
        size_t tmp = p / half_dim;
        size_t head = tmp % n_heads;
        size_t seq = tmp / n_heads;
        float pos = static_cast<float>(pos_ids[seq]);
        float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        float angle = pos / powf(theta, exponent);
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        size_t idx = seq * n_heads * head_dim + head * head_dim + j;
        float a = Caster<T>::to(input[idx]);
        float b = Caster<T>::to(input[idx + half_dim]);
        out[idx] = Caster<T>::from(a * cos_a - b * sin_a);
        out[idx + half_dim] = Caster<T>::from(a * sin_a + b * cos_a);
    }
}

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    const size_t total = seq_len * n_heads * (head_dim / 2);
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<const float *>(in),
                                         reinterpret_cast<const int64_t *>(pos_ids),
                                         reinterpret_cast<float *>(out), seq_len, n_heads, head_dim, theta);
        break;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16 *>(in),
                                         reinterpret_cast<const int64_t *>(pos_ids),
                                         reinterpret_cast<__nv_bfloat16 *>(out), seq_len, n_heads, head_dim, theta);
        break;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<const __half *>(in),
                                         reinterpret_cast<const int64_t *>(pos_ids),
                                         reinterpret_cast<__half *>(out), seq_len, n_heads, head_dim, theta);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia rope");
    }
}

}
