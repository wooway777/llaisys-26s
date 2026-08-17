#include "rms_norm_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight,
                                 size_t rows, size_t cols, float eps) {
    size_t row = blockIdx.x;
    if (row >= rows) return;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (size_t c = 0; c < cols; c++) {
        float v = llaisys::utils::cast<float>(in[row * cols + c]);
        sum_sq += v * v;
    }
    float rms = sqrtf(sum_sq / static_cast<float>(cols) + eps);
    float inv_rms = 1.0f / rms;

    // Normalize and scale
    for (size_t c = 0; c < cols; c++) {
        float v = llaisys::utils::cast<float>(in[row * cols + c]);
        float w = llaisys::utils::cast<float>(weight[c]);
        out[row * cols + c] = llaisys::utils::cast<T>(v * inv_rms * w);
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t rows, size_t cols, float eps) {
    const int blocks = rows;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<blocks, 1>>>(reinterpret_cast<float *>(out),
                                        reinterpret_cast<const float *>(in),
                                        reinterpret_cast<const float *>(weight),
                                        rows, cols, eps);
        break;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<blocks, 1>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                        reinterpret_cast<const llaisys::bf16_t *>(in),
                                        reinterpret_cast<const llaisys::bf16_t *>(weight),
                                        rows, cols, eps);
        break;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<blocks, 1>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                        reinterpret_cast<const llaisys::fp16_t *>(in),
                                        reinterpret_cast<const llaisys::fp16_t *>(weight),
                                        rows, cols, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
