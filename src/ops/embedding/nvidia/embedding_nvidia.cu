#include "embedding_nvidia.hpp"

#include "../../nvidia/common.cuh"

#include <cstdint>

namespace llaisys::ops::nvidia {

__global__ void embeddingKernel(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t n,
    size_t hidden) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = n * hidden;
    if (i >= total) {
        return;
    }

    size_t row = i / hidden;
    size_t col = i % hidden;
    int64_t token = reinterpret_cast<const int64_t *>(index)[row];
    size_t weight_i = static_cast<size_t>(token) * hidden + col;

    float value = loadScalar(weight, weight_i, dtype);
    storeScalar(out, i, dtype, value);
}

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t n,
    size_t hidden,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    size_t total = n * hidden;
    int threads = 256;
    embeddingKernel<<<blocksFor(total, threads), threads, 0, toCudaStream(stream)>>>(
        out, index, weight, dtype, n, hidden);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace llaisys::ops::nvidia
