#include "rope_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cmath>

#define ROPE_BLOCK_SIZE 256

// One thread per rotation pair (s, h, d) with d < head_dim/2.
// Matches the CPU half-split convention: pair elements are (d, half + d).
// Both values are read before writing, so in-place (out == in) is safe.
template <typename T>
__global__ void ropeKernel(T *out, const T *in, const long long *pos_ids, size_t seq_len, size_t n_heads,
                           size_t head_dim, float theta) {
    size_t half = head_dim / 2;
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seq_len * n_heads * half;
    if (t >= total) {
        return;
    }

    size_t d = t % half;
    size_t h = (t / half) % n_heads;
    size_t s = t / (half * n_heads);

    float pos = static_cast<float>(pos_ids[s]);
    float freq = pos / powf(theta, 2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float sin_v = sinf(freq);
    float cos_v = cosf(freq);

    size_t base = (s * n_heads + h) * head_dim;
    float a = toFloat(in[base + d]);
    float b = toFloat(in[base + half + d]);
    out[base + d] = fromFloat<T>(a * cos_v - b * sin_v);
    out[base + half + d] = fromFloat<T>(b * cos_v + a * sin_v);
}

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len,
          size_t n_heads, size_t head_dim, float theta) {
    const long long *pos = reinterpret_cast<const long long *>(pos_ids);
    size_t total = seq_len * n_heads * (head_dim / 2);
    dim3 blockDim(ROPE_BLOCK_SIZE);
    dim3 gridDim((total + blockDim.x - 1) / blockDim.x);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        ropeKernel<float><<<gridDim, blockDim>>>(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                                                 pos, seq_len, n_heads, head_dim, theta);
        break;
    case LLAISYS_DTYPE_BF16:
        ropeKernel<__nv_bfloat16><<<gridDim, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                                         reinterpret_cast<const __nv_bfloat16 *>(in), pos, seq_len,
                                                         n_heads, head_dim, theta);
        break;
    case LLAISYS_DTYPE_F16:
        ropeKernel<__half><<<gridDim, blockDim>>>(reinterpret_cast<__half *>(out),
                                                  reinterpret_cast<const __half *>(in), pos, seq_len, n_heads,
                                                  head_dim, theta);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
