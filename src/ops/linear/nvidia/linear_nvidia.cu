#include "linear_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

// Simple tiled matrix multiplication: Y[M,N] = X[M,K] * W[N,K]^T + bias[N]
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                               size_t M, size_t K, size_t N, bool has_bias) {
    size_t row = blockIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) {
        float x = llaisys::utils::cast<float>(in[row * K + k]);
        float w = llaisys::utils::cast<float>(weight[col * K + k]);
        sum += x * w;
    }
    if (has_bias) {
        sum += llaisys::utils::cast<float>(bias[col]);
    }
    out[row * N + col] = llaisys::utils::cast<T>(sum);
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type,
            size_t M, size_t K, size_t N, bool has_bias) {
    const int threads = 256;
    dim3 blocks((N + threads - 1) / threads, M);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                            reinterpret_cast<const float *>(in),
                                            reinterpret_cast<const float *>(weight),
                                            reinterpret_cast<const float *>(bias),
                                            M, K, N, has_bias);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                            reinterpret_cast<const llaisys::bf16_t *>(in),
                                            reinterpret_cast<const llaisys::bf16_t *>(weight),
                                            reinterpret_cast<const llaisys::bf16_t *>(bias),
                                            M, K, N, has_bias);
        break;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                            reinterpret_cast<const llaisys::fp16_t *>(in),
                                            reinterpret_cast<const llaisys::fp16_t *>(weight),
                                            reinterpret_cast<const llaisys::fp16_t *>(bias),
                                            M, K, N, has_bias);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
