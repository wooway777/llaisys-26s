#include "add_nvidia.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void add_kernel(const T *a, const T *b, T *c, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        c[i] = a[i] + b[i];
    }
}

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((numel + threads - 1) / threads);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<const float *>(a),
                                        reinterpret_cast<const float *>(b),
                                        reinterpret_cast<float *>(c), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16 *>(a),
                                        reinterpret_cast<const __nv_bfloat16 *>(b),
                                        reinterpret_cast<__nv_bfloat16 *>(c), numel);
        break;
    case LLAISYS_DTYPE_F16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<const __half *>(a),
                                        reinterpret_cast<const __half *>(b),
                                        reinterpret_cast<__half *>(c), numel);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia add");
    }
}

}


