#include "rope_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

// RoPE：前后半分组旋转。布局 [seq, head, dim] 展平。
// 对 dim 对 (j, j+half)：out_a = a*cos - b*sin, out_b = b*cos + a*sin
// angle = pos / theta^(2j/head_dim)
template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    size_t total = seq_len * num_heads * head_dim;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;

    size_t half = head_dim / 2;
    size_t dim = i % head_dim;
    size_t hs = i / head_dim;          // (seq, head) 展平
    size_t seq = hs / num_heads;
    size_t j = dim < half ? dim : dim - half;

    int64_t p = pos_ids[seq];
    float angle = static_cast<float>(p) / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
    float c = cosf(angle);
    float s = sinf(angle);

    if (dim < half) {
        float a = llaisys::ops::nvidia::to_float(in[i]);
        float b = llaisys::ops::nvidia::to_float(in[hs * head_dim + half + dim]);
        out[i] = llaisys::ops::nvidia::from_float<T>(a * c - b * s);
    } else {
        float a = llaisys::ops::nvidia::to_float(in[hs * head_dim + dim - half]);
        float b = llaisys::ops::nvidia::to_float(in[i]);
        out[i] = llaisys::ops::nvidia::from_float<T>(b * c + a * s);
    }
}

namespace llaisys::ops::nvidia {

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t type, size_t seq_len, size_t num_heads, size_t head_dim,
          float theta) {
    const size_t block = 256;
    const size_t total = seq_len * num_heads * head_dim;
    const size_t grid = (total + block - 1) / block;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                     reinterpret_cast<const float *>(in),
                                     reinterpret_cast<const int64_t *>(pos_ids),
                                     seq_len, num_heads, head_dim, theta);
        return;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                     reinterpret_cast<const llaisys::bf16_t *>(in),
                                     reinterpret_cast<const int64_t *>(pos_ids),
                                     seq_len, num_heads, head_dim, theta);
        return;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                     reinterpret_cast<const llaisys::fp16_t *>(in),
                                     reinterpret_cast<const int64_t *>(pos_ids),
                                     seq_len, num_heads, head_dim, theta);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
