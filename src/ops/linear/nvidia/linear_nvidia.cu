#include "linear_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void linear_kernel(const T *input, const T *weight, const T *bias, T *out,
                              size_t M, size_t N, size_t K) {
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < M * N) {
        size_t i = p / N;
        size_t j = p % N;
        float sum = 0.0f;
        if (bias != nullptr) {
            sum = Caster<T>::to(bias[j]);
        }
        for (size_t k = 0; k < K; ++k) {
            float x = Caster<T>::to(input[i * K + k]);
            float w = Caster<T>::to(weight[j * K + k]);
            sum += x * w;
        }
        out[p] = Caster<T>::from(sum);
    }
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t M, size_t N, size_t K) {
    const size_t total = M * N;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<const float *>(in),
                                           reinterpret_cast<const float *>(weight),
                                           bias ? reinterpret_cast<const float *>(bias) : nullptr,
                                           reinterpret_cast<float *>(out), M, N, K);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16 *>(in),
                                           reinterpret_cast<const __nv_bfloat16 *>(weight),
                                           bias ? reinterpret_cast<const __nv_bfloat16 *>(bias) : nullptr,
                                           reinterpret_cast<__nv_bfloat16 *>(out), M, N, K);
        break;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<const __half *>(in),
                                           reinterpret_cast<const __half *>(weight),
                                           bias ? reinterpret_cast<const __half *>(bias) : nullptr,
                                           reinterpret_cast<__half *>(out), M, N, K);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia linear");
    }
}

}
