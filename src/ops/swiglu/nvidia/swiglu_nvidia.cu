#include "swiglu_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cmath>

#define SWIGLU_BLOCK_SIZE 256

// out[i] = up[i] * gate[i] * sigmoid(gate[i])
template <typename T>
__global__ void swigluKernel(T *out, const T *gate, const T *up, size_t size) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    float g = toFloat(gate[i]);
    float u = toFloat(up[i]);
    out[i] = fromFloat<T>(u * g / (1.0f + expf(-g)));
}

namespace llaisys::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t size) {
    dim3 blockDim(SWIGLU_BLOCK_SIZE);
    dim3 gridDim((size + blockDim.x - 1) / blockDim.x);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        swigluKernel<float><<<gridDim, blockDim>>>(reinterpret_cast<float *>(out),
                                                   reinterpret_cast<const float *>(gate),
                                                   reinterpret_cast<const float *>(up), size);
        break;
    case LLAISYS_DTYPE_BF16:
        swigluKernel<__nv_bfloat16><<<gridDim, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                                           reinterpret_cast<const __nv_bfloat16 *>(gate),
                                                           reinterpret_cast<const __nv_bfloat16 *>(up), size);
        break;
    case LLAISYS_DTYPE_F16:
        swigluKernel<__half><<<gridDim, blockDim>>>(reinterpret_cast<__half *>(out),
                                                    reinterpret_cast<const __half *>(gate),
                                                    reinterpret_cast<const __half *>(up), size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
