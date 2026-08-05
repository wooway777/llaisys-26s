#include "swiglu_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = llaisys::ops::nvidia::to_float(gate[i]);
        float u = llaisys::ops::nvidia::to_float(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = llaisys::ops::nvidia::from_float<T>(u * silu);
    }
}

namespace llaisys::ops::nvidia {

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t type, size_t numel) {
    const size_t block = 256;
    const size_t grid = (numel + block - 1) / block;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                       reinterpret_cast<const float *>(gate),
                                       reinterpret_cast<const float *>(up), numel);
        return;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                       reinterpret_cast<const llaisys::bf16_t *>(gate),
                                       reinterpret_cast<const llaisys::bf16_t *>(up), numel);
        return;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                       reinterpret_cast<const llaisys::fp16_t *>(gate),
                                       reinterpret_cast<const llaisys::fp16_t *>(up), numel);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
