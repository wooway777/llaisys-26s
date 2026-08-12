#include "swiglu_metax.hpp"

#include "../../metax/common.hpp"

namespace llaisys::ops::metax {

__global__ void swigluKernel(
    std::byte *out,
    const std::byte *gate,
    const std::byte *up,
    llaisysDataType_t dtype,
    size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) {
        return;
    }

    float g = loadScalar(gate, i, dtype);
    float u = loadScalar(up, i, dtype);
    float sigmoid = 1.0f / (1.0f + expf(-g));
    storeScalar(out, i, dtype, u * g * sigmoid);
}

void swiglu(
    std::byte *out,
    const std::byte *gate,
    const std::byte *up,
    llaisysDataType_t dtype,
    size_t numel,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    int threads = 256;
    swigluKernel<<<blocksFor(numel, threads), threads, 0, toMcStream(stream)>>>(
        out, gate, up, dtype, numel);
    LLAISYS_MC_CHECK(mcGetLastError());
}

} // namespace llaisys::ops::metax
