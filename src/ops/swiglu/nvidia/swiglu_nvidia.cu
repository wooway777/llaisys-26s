#include "swiglu_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>

namespace llaisys::ops::nvidia {


template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float g = static_cast<float>(gate[idx]);
        float u = static_cast<float>(up[idx]);
        // sigmoid(g) = 1 / (1 + exp(-g))
        float sig = 1.0f / (1.0f + expf(-g));
        float result = u * g * sig;
        out[idx] = static_cast<T>(result);
    }
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    if (numel == 0) return;

    int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;

    switch (type) {
        case LLAISYS_DTYPE_F32:
            swiglu_kernel<float><<<grid_size, block_size>>>(
                reinterpret_cast<float*>(out),
                reinterpret_cast<const float*>(gate),
                reinterpret_cast<const float*>(up),
                numel);
            break;
        case LLAISYS_DTYPE_F16:
            swiglu_kernel<__half><<<grid_size, block_size>>>(
                reinterpret_cast<__half*>(out),
                reinterpret_cast<const __half*>(gate),
                reinterpret_cast<const __half*>(up),
                numel);
            break;
        case LLAISYS_DTYPE_BF16:
            swiglu_kernel<__nv_bfloat16><<<grid_size, block_size>>>(
                reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<const __nv_bfloat16*>(gate),
                reinterpret_cast<const __nv_bfloat16*>(up),
                numel);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia