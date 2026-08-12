#include "swiglu_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float g = llaisys::utils::cast<float>(gate[idx]);
        float u = llaisys::utils::cast<float>(up[idx]);
        float sigmoid_g = 1.0f / (1.0f + expf(-g));
        out[idx] = llaisys::utils::cast<T>(u * g * sigmoid_g);
    }
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t type, size_t numel) {
    const int threads = 256;
    const int blocks = (numel + threads - 1) / threads;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                           reinterpret_cast<const float *>(gate),
                                           reinterpret_cast<const float *>(up), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                           reinterpret_cast<const llaisys::bf16_t *>(gate),
                                           reinterpret_cast<const llaisys::bf16_t *>(up), numel);
        break;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                           reinterpret_cast<const llaisys::fp16_t *>(gate),
                                           reinterpret_cast<const llaisys::fp16_t *>(up), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
