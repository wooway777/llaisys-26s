#include "swiglu_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

#include <cmath>

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float gate_value = llaisys::device::nvidia::to_float<T>(gate[i]);
        const float silu = gate_value / (1.0f + expf(-gate_value));
        out[i] = llaisys::device::nvidia::from_float<T>(
            llaisys::device::nvidia::to_float<T>(up[i]) * silu);
    }
}

template <typename T>
void launch_swiglu(std::byte *out, const std::byte *gate, const std::byte *up, size_t numel) {
    const size_t blocks = (numel + kThreads - 1) / kThreads;
    swiglu_kernel<T><<<blocks, kThreads>>>(reinterpret_cast<T *>(out),
                                           reinterpret_cast<const T *>(gate),
                                           reinterpret_cast<const T *>(up),
                                           numel);
    llaisys::device::nvidia::check_cuda_launch("swiglu");
}
} // namespace

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t dtype, size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_swiglu<float>(out, gate, up, numel);
    case LLAISYS_DTYPE_BF16:
        return launch_swiglu<llaisys::bf16_t>(out, gate, up, numel);
    case LLAISYS_DTYPE_F16:
        return launch_swiglu<llaisys::fp16_t>(out, gate, up, numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
