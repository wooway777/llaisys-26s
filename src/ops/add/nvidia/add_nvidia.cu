#include "add_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        if constexpr (std::is_same_v<T, llaisys::bf16_t> || std::is_same_v<T, llaisys::fp16_t>) {
            c[idx] = llaisys::utils::cast<T>(llaisys::utils::cast<float>(a[idx]) + llaisys::utils::cast<float>(b[idx]));
        } else {
            c[idx] = a[idx] + b[idx];
        }
    }
}

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        add_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a),
            reinterpret_cast<const float *>(b), numel);
        break;
    case LLAISYS_DTYPE_F16:
        add_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(c), reinterpret_cast<const fp16_t *>(a),
            reinterpret_cast<const fp16_t *>(b), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        add_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(c), reinterpret_cast<const bf16_t *>(a),
            reinterpret_cast<const bf16_t *>(b), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
