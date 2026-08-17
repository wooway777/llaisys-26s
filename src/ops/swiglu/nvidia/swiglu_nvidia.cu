#include "swiglu_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cmath>

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        float g = llaisys::utils::cast<float>(gate[i]);
        float u = llaisys::utils::cast<float>(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = llaisys::utils::cast<T>(u * silu);
    }
}

namespace llaisys::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t dtype, size_t numel) {
    int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate),
            reinterpret_cast<const float *>(up), numel);
        break;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(gate),
            reinterpret_cast<const fp16_t *>(up), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(gate),
            reinterpret_cast<const bf16_t *>(up), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
