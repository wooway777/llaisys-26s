#include "rms_norm_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 每个线程处理一整行 [row, :] 的 RMS 归一化
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight,
                                size_t rows, size_t columns, float eps) {
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; row < rows; row += stride) {
        float sum_square = 0.0f;
        for (size_t col = 0; col < columns; col++) {
            const float x = to_float(in[row * columns + col]);
            sum_square += x * x;
        }
        const float mean_square = sum_square / static_cast<float>(columns);
        const float scale = 1.0f / sqrtf(mean_square + eps);

        for (size_t col = 0; col < columns; col++) {
            const float x = to_float(in[row * columns + col]);
            const float w = to_float(weight[col]);
            out[row * columns + col] = from_float<T>(x * scale * w);
        }
    }
}

void rms_norm(std::byte *out,
              const std::byte *in,
              const std::byte *weight,
              llaisysDataType_t dtype,
              size_t rows,
              size_t columns,
              float eps) {
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            rows, columns, eps);
        break;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            rows, columns, eps);
        break;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            rows, columns, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia