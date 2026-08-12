#include "linear_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 朴素矩阵乘 Kernel：out[row, oc] = sum_k in[row, k] * weight[oc, k] + bias[oc]
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t rows, size_t in_features, size_t out_features) {
    const size_t total = rows * out_features;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; idx < total; idx += stride) {
        const size_t row = idx / out_features;
        const size_t oc = idx % out_features;

        float sum = 0.0f;
        for (size_t k = 0; k < in_features; k++) {
            sum += to_float(in[row * in_features + k]) * to_float(weight[oc * in_features + k]);
        }
        if (bias != nullptr) {
            sum += to_float(bias[oc]);
        }
        out[idx] = from_float<T>(sum);
    }
}

void linear(std::byte *out,
            const std::byte *in,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t rows,
            size_t in_features,
            size_t out_features) {
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows, in_features, out_features);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia