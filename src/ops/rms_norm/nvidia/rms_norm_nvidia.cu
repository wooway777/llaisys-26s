#include "rms_norm_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight, size_t rows, size_t hidden_size, float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float reduction[];
    const size_t column = threadIdx.x;
    float sum = 0.0f;
    for (size_t i = column; i < hidden_size; i += blockDim.x) {
        const float value = llaisys::ops::nvidia::detail::to_float(in[row * hidden_size + i]);
        sum += value * value;
    }
    reduction[column] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (column < stride) reduction[column] += reduction[column + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(reduction[0] / static_cast<float>(hidden_size) + eps);
    for (size_t i = column; i < hidden_size; i += blockDim.x) {
        const float value = llaisys::ops::nvidia::detail::to_float(in[row * hidden_size + i]);
        const float scale = llaisys::ops::nvidia::detail::to_float(weight[i]);
        out[row * hidden_size + i] = llaisys::ops::nvidia::detail::from_float<T>(value * inv_rms * scale);
    }
}

template <typename T>
void launch(T *out, const T *in, const T *weight, size_t rows, size_t hidden_size, float eps) {
    constexpr int threads = 256;
    rms_norm_kernel<<<static_cast<unsigned int>(rows), threads, threads * sizeof(float)>>>(out, in, weight, rows, hidden_size, eps);
}
} // namespace

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t dtype,
              size_t rows, size_t hidden_size, float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), rows, hidden_size, eps); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(in), reinterpret_cast<const __half *>(weight), rows, hidden_size, eps); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in), reinterpret_cast<const __nv_bfloat16 *>(weight), rows, hidden_size, eps); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("rms_norm kernel launch");
}
} // namespace llaisys::ops::nvidia
