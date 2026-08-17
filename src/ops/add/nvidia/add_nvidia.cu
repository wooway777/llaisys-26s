#include "add_nvidia.cuh"

#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        if constexpr (std::is_same_v<T, llaisys::bf16_t> || std::is_same_v<T, llaisys::fp16_t>) {
            c[idx] = llaisys::utils::cast<T>(
                llaisys::utils::cast<float>(a[idx]) + llaisys::utils::cast<float>(b[idx]));
        } else {
            c[idx] = a[idx] + b[idx];
        }
    }
}

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    const int threads = 256;
    const int blocks = (numel + threads - 1) / threads;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(c),
                                        reinterpret_cast<const float *>(a),
                                        reinterpret_cast<const float *>(b), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(c),
                                        reinterpret_cast<const llaisys::bf16_t *>(a),
                                        reinterpret_cast<const llaisys::bf16_t *>(b), numel);
        break;
    case LLAISYS_DTYPE_F16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(c),
                                        reinterpret_cast<const llaisys::fp16_t *>(a),
                                        reinterpret_cast<const llaisys::fp16_t *>(b), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
