#include "rope_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids, size_t seq_len,
                            size_t n_heads, size_t head_dim, float theta) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t half_dim = head_dim / 2;
    const size_t pairs = seq_len * n_heads * half_dim;
    if (i >= pairs) return;
    const size_t pair_index = i % half_dim;
    const size_t vector_index = i / half_dim;
    const size_t sequence_index = vector_index / n_heads;
    const size_t base = vector_index * head_dim;
    const float angle = static_cast<float>(pos_ids[sequence_index]) /
                        powf(theta, 2.0f * static_cast<float>(pair_index) / static_cast<float>(head_dim));
    const float sine = sinf(angle);
    const float cosine = cosf(angle);
    const float a = llaisys::ops::nvidia::detail::to_float(in[base + pair_index]);
    const float b = llaisys::ops::nvidia::detail::to_float(in[base + half_dim + pair_index]);
    out[base + pair_index] = llaisys::ops::nvidia::detail::from_float<T>(a * cosine - b * sine);
    out[base + half_dim + pair_index] = llaisys::ops::nvidia::detail::from_float<T>(b * cosine + a * sine);
}

template <typename T>
void launch(T *out, const T *in, const int64_t *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    constexpr int threads = 256;
    rope_kernel<<<llaisys::ops::nvidia::detail::blocks_for(seq_len * n_heads * (head_dim / 2), threads), threads>>>(
        out, in, pos_ids, seq_len, n_heads, head_dim, theta);
}
} // namespace

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t dtype,
          size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    const auto *positions = reinterpret_cast<const int64_t *>(pos_ids);
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), positions, seq_len, n_heads, head_dim, theta); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(in), positions, seq_len, n_heads, head_dim, theta); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in), positions, seq_len, n_heads, head_dim, theta); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("rope kernel launch");
}
} // namespace llaisys::ops::nvidia
