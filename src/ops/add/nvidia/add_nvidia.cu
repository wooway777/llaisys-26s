#include "add_nvidia.hpp"

#include "../../nvidia/common.cuh"

namespace llaisys::ops::nvidia {

__global__ void addKernel(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    llaisysDataType_t dtype,
    size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) {
        return;
    }

    float av = loadScalar(a, i, dtype);
    float bv = loadScalar(b, i, dtype);
    storeScalar(c, i, dtype, av + bv);
}

void add(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    llaisysDataType_t dtype,
    size_t numel,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    int threads = 256;
    addKernel<<<blocksFor(numel, threads), threads, 0, toCudaStream(stream)>>>(
        c, a, b, dtype, numel);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace llaisys::ops::nvidia
