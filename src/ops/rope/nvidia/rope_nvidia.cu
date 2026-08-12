#include "rope_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                             size_t seqlen, size_t nhead, size_t hd, float theta) {
    size_t half_hd = hd / 2;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seqlen * nhead * half_hd;
    if (idx >= total) return;

    // Decode flat index: idx = s * (nhead * half_hd) + h * half_hd + j
    size_t s = idx / (nhead * half_hd);
    size_t rem = idx % (nhead * half_hd);
    size_t h = rem / half_hd;
    size_t j = rem % half_hd;

    int64_t pos = pos_ids[s];
    float freq = static_cast<float>(pos) / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(hd));
    float cos_val = cosf(freq);
    float sin_val = sinf(freq);

    size_t base = s * nhead * hd + h * hd;
    size_t idx_a = base + j;
    size_t idx_b = base + j + half_hd;

    float a = llaisys::utils::cast<float>(in[idx_a]);
    float b = llaisys::utils::cast<float>(in[idx_b]);

    out[idx_a] = llaisys::utils::cast<T>(a * cos_val - b * sin_val);
    out[idx_b] = llaisys::utils::cast<T>(b * cos_val + a * sin_val);
}

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t type, size_t seqlen, size_t nhead, size_t hd, float theta) {
    size_t half_hd = hd / 2;
    size_t total = seqlen * nhead * half_hd;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                          reinterpret_cast<const float *>(in),
                                          reinterpret_cast<const int64_t *>(pos_ids),
                                          seqlen, nhead, hd, theta);
        break;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                          reinterpret_cast<const llaisys::bf16_t *>(in),
                                          reinterpret_cast<const int64_t *>(pos_ids),
                                          seqlen, nhead, hd, theta);
        break;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                          reinterpret_cast<const llaisys::fp16_t *>(in),
                                          reinterpret_cast<const int64_t *>(pos_ids),
                                          seqlen, nhead, hd, theta);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
