#include "rms_norm_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cmath>

template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight, size_t rows, size_t hidden_size, float eps) {
    size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    float sum_sq = 0.0f;
    for (size_t col = 0; col < hidden_size; ++col) {
        float x = llaisys::ops::nvidia::to_float(in[row * hidden_size + col]);
        sum_sq += x * x;
    }

    float scale = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    for (size_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
        float x = llaisys::ops::nvidia::to_float(in[row * hidden_size + col]);
        float w = llaisys::ops::nvidia::to_float(weight[col]);
        out[row * hidden_size + col] = llaisys::ops::nvidia::from_float<T>(x * scale * w);
    }
}

template <typename T>
void launch_rms_norm(T *out, const T *in, const T *weight, size_t rows, size_t hidden_size, float eps) {
    rms_norm_kernel<<<static_cast<int>(rows), 256>>>(out, in, weight, rows, hidden_size, eps);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t hidden_size, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_rms_norm(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), rows, hidden_size, eps);
    case LLAISYS_DTYPE_F16:
        return launch_rms_norm(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(in), reinterpret_cast<const __half *>(weight), rows, hidden_size, eps);
    case LLAISYS_DTYPE_BF16:
        return launch_rms_norm(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in), reinterpret_cast<const __nv_bfloat16 *>(weight), rows, hidden_size, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
