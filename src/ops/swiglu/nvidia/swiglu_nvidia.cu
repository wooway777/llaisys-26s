#include "swiglu_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cmath>

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    float gate_val = llaisys::ops::nvidia::to_float(gate[idx]);
    float up_val = llaisys::ops::nvidia::to_float(up[idx]);
    float silu = gate_val / (1.0f + expf(-gate_val));
    out[idx] = llaisys::ops::nvidia::from_float<T>(up_val * silu);
}

template <typename T>
void launch_swiglu(T *out, const T *gate, const T *up, size_t numel) {
    constexpr int block = 256;
    int grid = static_cast<int>((numel + block - 1) / block);
    swiglu_kernel<<<grid, block>>>(out, gate, up, numel);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_swiglu(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate), reinterpret_cast<const float *>(up), numel);
    case LLAISYS_DTYPE_F16:
        return launch_swiglu(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(gate), reinterpret_cast<const __half *>(up), numel);
    case LLAISYS_DTYPE_BF16:
        return launch_swiglu(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(gate), reinterpret_cast<const __nv_bfloat16 *>(up), numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
