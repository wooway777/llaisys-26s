#include "add_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    float value = llaisys::ops::nvidia::to_float(a[idx]) + llaisys::ops::nvidia::to_float(b[idx]);
    c[idx] = llaisys::ops::nvidia::from_float<T>(value);
}

template <typename T>
void launch_add(T *c, const T *a, const T *b, size_t numel) {
    constexpr int block = 256;
    int grid = static_cast<int>((numel + block - 1) / block);
    add_kernel<<<grid, block>>>(c, a, b, numel);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_add(reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a), reinterpret_cast<const float *>(b), numel);
    case LLAISYS_DTYPE_F16:
        return launch_add(reinterpret_cast<__half *>(c), reinterpret_cast<const __half *>(a), reinterpret_cast<const __half *>(b), numel);
    case LLAISYS_DTYPE_BF16:
        return launch_add(reinterpret_cast<__nv_bfloat16 *>(c), reinterpret_cast<const __nv_bfloat16 *>(a), reinterpret_cast<const __nv_bfloat16 *>(b), numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
