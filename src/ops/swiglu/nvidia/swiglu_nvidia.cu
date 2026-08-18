#include "swiglu_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

// SwiGLU 逐元素 Kernel: out[i] = up[i] * (gate[i] / (1 + exp(-gate[i])))
template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; i < numel; i += stride) {
        const float g = to_float(gate[i]);
        const float u = to_float(up[i]);
        const float swish = g / (1.0f + expf(-g));
        out[i] = from_float<T>(u * swish);
    }
}

void swiglu(std::byte *out,
            const std::byte *gate,
            const std::byte *up,
            llaisysDataType_t dtype,
            size_t numel) {
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(gate),
            reinterpret_cast<const float *>(up),
            numel);
        break;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(gate),
            reinterpret_cast<const llaisys::fp16_t *>(up),
            numel);
        break;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(gate),
            reinterpret_cast<const llaisys::bf16_t *>(up),
            numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia