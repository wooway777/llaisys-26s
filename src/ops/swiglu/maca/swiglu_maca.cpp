#include "swiglu_maca.cuh"
#include "../../maca_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void swigluKernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float g = llaisys::ops::maca::toFloat(gate[idx]);
        float u = llaisys::ops::maca::toFloat(up[idx]);
        out[idx] = llaisys::ops::maca::fromFloat<T>(u * g / (1.0f + expf(-g)));
    }
}

template <typename T>
void launch(T *out, const T *gate, const T *up, size_t numel) {
    int block = 256;
    swigluKernel<<<llaisys::ops::maca::gridSize(numel, block), block>>>(out, gate, up, numel);
    LLAISYS_MACA_CHECK(mcGetLastError());
}
} // namespace

namespace llaisys::ops::maca {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate), reinterpret_cast<const float *>(up), numel);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(gate), reinterpret_cast<const llaisys::fp16_t *>(up), numel);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(gate), reinterpret_cast<const llaisys::bf16_t *>(up), numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::maca
