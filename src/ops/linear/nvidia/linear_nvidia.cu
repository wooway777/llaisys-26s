#include "linear_nvidia.hpp"

#include "../../nvidia/common.cuh"

namespace llaisys::ops::nvidia {

__global__ void linearKernel(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t in_features,
    size_t out_features) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * out_features;
    if (i >= total) {
        return;
    }

    size_t row = i / out_features;
    size_t out_col = i % out_features;

    float acc = 0.0f;
    if (bias != nullptr) {
        acc = loadScalar(bias, out_col, dtype);
    }

    for (size_t k = 0; k < in_features; ++k) {
        float x = loadScalar(in, row * in_features + k, dtype);
        float w = loadScalar(weight, out_col * in_features + k, dtype);
        acc += x * w;
    }

    storeScalar(out, i, dtype, acc);
}

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t in_features,
    size_t out_features,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    size_t total = m * out_features;
    int threads = 256;
    linearKernel<<<blocksFor(total, threads), threads, 0, toCudaStream(stream)>>>(
        out, in, weight, bias, dtype, m, in_features, out_features);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace llaisys::ops::nvidia
