#include "rope_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cmath>

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            float theta, size_t seqlen, size_t nhead, size_t d) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seqlen * nhead;
    size_t half_d = d / 2;

    if (idx < total) {
        size_t s = idx / nhead;
        size_t h = idx % nhead;

        int64_t pos = pos_ids[s];
        float pos_f = static_cast<float>(pos);

        const T *x = in + (s * nhead + h) * d;
        T *y = out + (s * nhead + h) * d;

        for (size_t j = 0; j < half_d; j++) {
            float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(d);
            float freq = pos_f / powf(theta, exponent);
            float cos_freq = cosf(freq);
            float sin_freq = sinf(freq);

            float a = llaisys::utils::cast<float>(x[j]);
            float b = llaisys::utils::cast<float>(x[j + half_d]);

            y[j] = llaisys::utils::cast<T>(a * cos_freq - b * sin_freq);
            y[j + half_d] = llaisys::utils::cast<T>(b * cos_freq + a * sin_freq);
        }
    }
}

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, llaisysDataType_t pos_dtype,
          float theta, size_t seqlen, size_t nhead, size_t d) {
    const auto *pos_ptr = reinterpret_cast<const int64_t *>(pos_ids);
    size_t total = seqlen * nhead;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            pos_ptr, theta, seqlen, nhead, d);
        break;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
            pos_ptr, theta, seqlen, nhead, d);
        break;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
            pos_ptr, theta, seqlen, nhead, d);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
