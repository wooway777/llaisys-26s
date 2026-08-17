#include "linear_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

// One thread per output element: out[row, out_col] = sum_k in[row,k] * w[out_col,k] (+ bias).
// All accumulation happens in f32, exactly like the CPU kernel.
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t rows, size_t in_features, size_t out_features) {
    const size_t total = rows * out_features;
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const size_t row = i / out_features;
    const size_t out_col = i % out_features;

    float sum = bias ? llaisys::device::nvidia::to_float<T>(bias[out_col]) : 0.0f;
    const T *in_row = in + row * in_features;
    const T *weight_row = weight + out_col * in_features;
    for (size_t k = 0; k < in_features; k++) {
        sum += llaisys::device::nvidia::to_float<T>(in_row[k])
               * llaisys::device::nvidia::to_float<T>(weight_row[k]);
    }
    out[i] = llaisys::device::nvidia::from_float<T>(sum);
}

template <typename T>
void launch_linear(std::byte *out, const std::byte *in, const std::byte *weight,
                   const std::byte *bias, size_t rows, size_t in_features, size_t out_features) {
    const size_t total = rows * out_features;
    const size_t blocks = (total + kThreads - 1) / kThreads;
    linear_kernel<T><<<blocks, kThreads>>>(reinterpret_cast<T *>(out),
                                           reinterpret_cast<const T *>(in),
                                           reinterpret_cast<const T *>(weight),
                                           reinterpret_cast<const T *>(bias),
                                           rows, in_features, out_features);
    llaisys::device::nvidia::check_cuda_launch("linear");
}
} // namespace

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype,
            size_t rows, size_t in_features, size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_linear<float>(out, in, weight, bias, rows, in_features, out_features);
    case LLAISYS_DTYPE_BF16:
        return launch_linear<llaisys::bf16_t>(out, in, weight, bias, rows, in_features, out_features);
    case LLAISYS_DTYPE_F16:
        return launch_linear<llaisys::fp16_t>(out, in, weight, bias, rows, in_features, out_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
