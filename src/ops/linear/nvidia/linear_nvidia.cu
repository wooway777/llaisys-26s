#include "linear_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias, size_t m, size_t n, size_t k) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * n;
    if (idx >= total) {
        return;
    }

    size_t row = idx / n;
    size_t col = idx % n;
    float acc = 0.0f;

    for (size_t inner = 0; inner < k; ++inner) {
        float x = llaisys::ops::nvidia::to_float(in[row * k + inner]);
        float w = llaisys::ops::nvidia::to_float(weight[col * k + inner]);
        acc += x * w;
    }

    if (bias != nullptr) {
        acc += llaisys::ops::nvidia::to_float(bias[col]);
    }

    out[idx] = llaisys::ops::nvidia::from_float<T>(acc);
}

template <typename T>
void launch_linear(T *out, const T *in, const T *weight, const T *bias, size_t m, size_t n, size_t k) {
    constexpr int block = 256;
    size_t total = m * n;
    int grid = static_cast<int>((total + block - 1) / block);
    linear_kernel<<<grid, block>>>(out, in, weight, bias, m, n, k);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t m, size_t n, size_t k) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_linear(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias), m, n, k);
    case LLAISYS_DTYPE_F16:
        return launch_linear(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(in), reinterpret_cast<const __half *>(weight), reinterpret_cast<const __half *>(bias), m, n, k);
    case LLAISYS_DTYPE_BF16:
        return launch_linear(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in), reinterpret_cast<const __nv_bfloat16 *>(weight), reinterpret_cast<const __nv_bfloat16 *>(bias), m, n, k);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
