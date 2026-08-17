#include "add_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        c[i] = llaisys::device::nvidia::from_float<T>(
            llaisys::device::nvidia::to_float<T>(a[i]) +
            llaisys::device::nvidia::to_float<T>(b[i]));
    }
}

template <typename T>
void launch_add(std::byte *c, const std::byte *a, const std::byte *b, size_t numel) {
    const size_t blocks = (numel + kThreads - 1) / kThreads;
    add_kernel<T><<<blocks, kThreads>>>(reinterpret_cast<T *>(c),
                                        reinterpret_cast<const T *>(a),
                                        reinterpret_cast<const T *>(b),
                                        numel);
    llaisys::device::nvidia::check_cuda_launch("add");
}
} // namespace

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_add<float>(c, a, b, numel);
    case LLAISYS_DTYPE_BF16:
        return launch_add<llaisys::bf16_t>(c, a, b, numel);
    case LLAISYS_DTYPE_F16:
        return launch_add<llaisys::fp16_t>(c, a, b, numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
