#include "rms_norm_nvidia.hpp"

#include "../../nvidia/common.cuh"

namespace llaisys::ops::nvidia {

__global__ void rmsNormKernel(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t rows,
    size_t hidden,
    float eps) {
    constexpr int BLOCK = 256;
    __shared__ float s_sum[BLOCK];

    size_t row = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (size_t col = tid; col < hidden; col += BLOCK) {
        float x = loadScalar(in, row * hidden + col, dtype);
        sum += x * x;
    }

    s_sum[tid] = sum;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(hidden) + eps);

    for (size_t col = tid; col < hidden; col += BLOCK) {
        float x = loadScalar(in, row * hidden + col, dtype);
        float w = loadScalar(weight, col, dtype);
        storeScalar(out, row * hidden + col, dtype, x * inv_rms * w);
    }
}

void rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t rows,
    size_t hidden,
    float eps,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    rmsNormKernel<<<static_cast<int>(rows), 256, 0, toCudaStream(stream)>>>(
        out, in, weight, dtype, rows, hidden, eps);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace llaisys::ops::nvidia
