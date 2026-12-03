#include "swiglu_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <cmath>
#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void swiglu_kernel(const T *gate, const T *up, T *out, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        float g = Caster<T>::to(gate[i]);
        float u = Caster<T>::to(up[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = Caster<T>::from(sig * u * g);
    }
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((numel + threads - 1) / threads);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<const float *>(gate),
                                           reinterpret_cast<const float *>(up),
                                           reinterpret_cast<float *>(out), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16 *>(gate),
                                           reinterpret_cast<const __nv_bfloat16 *>(up),
                                           reinterpret_cast<__nv_bfloat16 *>(out), numel);
        break;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<const __half *>(gate),
                                           reinterpret_cast<const __half *>(up),
                                           reinterpret_cast<__half *>(out), numel);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia swiglu");
    }
}

}
