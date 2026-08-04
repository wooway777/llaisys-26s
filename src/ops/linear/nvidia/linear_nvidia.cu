#include "linear_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>

// Y = xW^T + b
// x: [batch, in_dim], W: [out_dim, in_dim], b: [out_dim], Y: [batch, out_dim]
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t batch, size_t in_dim, size_t out_dim) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < batch && j < out_dim) {
        const T *x_row = in + i * in_dim;
        const T *w_row = weight + j * in_dim;

        float sum = 0.0f;
        for (size_t k = 0; k < in_dim; k++) {
            sum += llaisys::utils::cast<float>(x_row[k]) * llaisys::utils::cast<float>(w_row[k]);
        }

        if (bias) {
            sum += llaisys::utils::cast<float>(bias[j]);
        }

        out[i * out_dim + j] = llaisys::utils::cast<T>(sum);
    }
}

namespace llaisys::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype,
            size_t batch, size_t in_dim, size_t out_dim) {
    dim3 block_size(16, 16);
    dim3 grid_size((batch + 15) / 16, (out_dim + 15) / 16);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            bias ? reinterpret_cast<const float *>(bias) : nullptr,
            batch, in_dim, out_dim);
        break;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
            reinterpret_cast<const fp16_t *>(weight),
            bias ? reinterpret_cast<const fp16_t *>(bias) : nullptr,
            batch, in_dim, out_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
            reinterpret_cast<const bf16_t *>(weight),
            bias ? reinterpret_cast<const bf16_t *>(bias) : nullptr,
            batch, in_dim, out_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
