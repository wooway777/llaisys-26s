#include "swiglu_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    const float g = llaisys::ops::nvidia::detail::to_float(gate[i]);
    out[i] = llaisys::ops::nvidia::detail::from_float<T>(
        llaisys::ops::nvidia::detail::to_float(up[i]) * g / (1.0f + expf(-g)));
}

template <typename T>
void launch(T *out, const T *gate, const T *up, size_t numel) {
    constexpr int threads = 256;
    swiglu_kernel<<<llaisys::ops::nvidia::detail::blocks_for(numel, threads), threads>>>(out, gate, up, numel);
}
} // namespace

namespace llaisys::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t dtype, size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate), reinterpret_cast<const float *>(up), numel); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(gate), reinterpret_cast<const __half *>(up), numel); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(gate), reinterpret_cast<const __nv_bfloat16 *>(up), numel); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("swiglu kernel launch");
}
} // namespace llaisys::ops::nvidia
