#include "rms_norm_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cmath>

template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight,
                                float eps, size_t rows, size_t cols) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        const T *x_row = in + i * cols;
        T *y_row = out + i * cols;

        float sum_sq = 0.0f;
        for (size_t j = 0; j < cols; j++) {
            float val = llaisys::utils::cast<float>(x_row[j]);
            sum_sq += val * val;
        }

        float mean_sq = sum_sq / static_cast<float>(cols);
        float rms_inv = 1.0f / sqrtf(mean_sq + eps);

        for (size_t j = 0; j < cols; j++) {
            float val = llaisys::utils::cast<float>(x_row[j]);
            float w = llaisys::utils::cast<float>(weight[j]);
            y_row[j] = llaisys::utils::cast<T>(w * val * rms_inv);
        }
    }
}

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, float eps, size_t rows, size_t cols) {
    int block_size = 256;
    int grid_size = (rows + block_size - 1) / block_size;

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight), eps, rows, cols);
        break;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
            reinterpret_cast<const fp16_t *>(weight), eps, rows, cols);
        break;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
            reinterpret_cast<const bf16_t *>(weight), eps, rows, cols);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
