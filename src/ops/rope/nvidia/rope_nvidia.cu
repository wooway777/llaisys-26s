#include "rope_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    size_t half_dim = head_dim / 2;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seq_len * n_heads * half_dim;
    if (idx >= total) {
        return;
    }

    size_t j = idx % half_dim;
    size_t tmp = idx / half_dim;
    size_t head = tmp % n_heads;
    size_t seq = tmp / n_heads;
    size_t base = (seq * n_heads + head) * head_dim;

    double exponent = static_cast<double>(2 * j) / static_cast<double>(head_dim);
    double phi = static_cast<double>(pos_ids[seq]) / pow(static_cast<double>(theta), exponent);
    double sin_phi = sin(phi);
    double cos_phi = cos(phi);

    double a = static_cast<double>(llaisys::ops::nvidia::to_float(in[base + j]));
    double b = static_cast<double>(llaisys::ops::nvidia::to_float(in[base + half_dim + j]));

    out[base + j] = llaisys::ops::nvidia::from_float<T>(static_cast<float>(a * cos_phi - b * sin_phi));
    out[base + half_dim + j] = llaisys::ops::nvidia::from_float<T>(static_cast<float>(b * cos_phi + a * sin_phi));
}

template <typename T>
void launch_rope(T *out, const T *in, const int64_t *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    constexpr int block = 256;
    size_t total = seq_len * n_heads * (head_dim / 2);
    int grid = static_cast<int>((total + block - 1) / block);
    rope_kernel<<<grid, block>>>(out, in, pos_ids, seq_len, n_heads, head_dim, theta);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_rope(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
    case LLAISYS_DTYPE_F16:
        return launch_rope(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(in), reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return launch_rope(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in), reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
