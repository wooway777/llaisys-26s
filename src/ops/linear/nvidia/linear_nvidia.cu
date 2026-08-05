#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

// 每个输出元素一个线程：out[b][m] = Σ_n in[b][n] * W[m][n] (+ bias[m])
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t batch_size, size_t in_features, size_t out_features) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = batch_size * out_features;
    if (idx >= total)
        return;
    size_t b = idx / out_features;
    size_t m = idx % out_features;

    const T *in_row = in + b * in_features;
    const T *w_row = weight + m * in_features;
    float acc = 0.0f;
    for (size_t n = 0; n < in_features; ++n) {
        acc += llaisys::ops::nvidia::to_float(in_row[n]) * llaisys::ops::nvidia::to_float(w_row[n]);
    }
    if (bias)
        acc += llaisys::ops::nvidia::to_float(bias[m]);
    out[idx] = llaisys::ops::nvidia::from_float<T>(acc);
}

namespace llaisys::ops::nvidia {

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t batch_size,
            size_t in_features, size_t out_features) {
    const size_t block = 256;
    const size_t total = batch_size * out_features;
    const size_t grid = (total + block - 1) / block;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                       reinterpret_cast<const float *>(in),
                                       reinterpret_cast<const float *>(weight),
                                       reinterpret_cast<const float *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                       reinterpret_cast<const llaisys::bf16_t *>(in),
                                       reinterpret_cast<const llaisys::bf16_t *>(weight),
                                       reinterpret_cast<const llaisys::bf16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                       reinterpret_cast<const llaisys::fp16_t *>(in),
                                       reinterpret_cast<const llaisys::fp16_t *>(weight),
                                       reinterpret_cast<const llaisys::fp16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
