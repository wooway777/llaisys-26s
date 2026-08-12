#include "add_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

namespace {
template <typename T>
__global__ void add_kernel(T *out, const T *a, const T *b, size_t numel) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = llaisys::ops::nvidia::detail::from_float<T>(
        llaisys::ops::nvidia::detail::to_float(a[i]) + llaisys::ops::nvidia::detail::to_float(b[i]));
}

template <typename T>
void launch(T *out, const T *a, const T *b, size_t numel) {
    constexpr int threads = 256;
    add_kernel<<<llaisys::ops::nvidia::detail::blocks_for(numel, threads), threads>>>(out, a, b, numel);
}
} // namespace

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t dtype, size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a), reinterpret_cast<const float *>(b), numel); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(c), reinterpret_cast<const __half *>(a), reinterpret_cast<const __half *>(b), numel); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(c), reinterpret_cast<const __nv_bfloat16 *>(a), reinterpret_cast<const __nv_bfloat16 *>(b), numel); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("add kernel launch");
}
} // namespace llaisys::ops::nvidia
