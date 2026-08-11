#include "argmax_maca.cuh"
#include "../../maca_common.cuh"

#include <limits>

namespace {
template <typename T>
__global__ void argmaxKernel(int64_t *max_idx, T *max_val, const T *vals, size_t size) {
    float best = -3.402823466e+38F;
    int64_t best_idx = 0;
    for (size_t i = 0; i < size; ++i) {
        float val = llaisys::ops::maca::toFloat(vals[i]);
        if (val > best) {
            best = val;
            best_idx = static_cast<int64_t>(i);
        }
    }
    *max_idx = best_idx;
    *max_val = llaisys::ops::maca::fromFloat<T>(best);
}

template <typename T>
void launch(std::byte *max_idx, std::byte *max_val, const T *vals, size_t size) {
    argmaxKernel<<<1, 1>>>(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<T *>(max_val), vals, size);
    LLAISYS_MACA_CHECK(mcGetLastError());
}
} // namespace

namespace llaisys::ops::maca {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(max_idx, max_val, reinterpret_cast<const float *>(vals), size);
    case LLAISYS_DTYPE_F16:
        return launch(max_idx, max_val, reinterpret_cast<const llaisys::fp16_t *>(vals), size);
    case LLAISYS_DTYPE_BF16:
        return launch(max_idx, max_val, reinterpret_cast<const llaisys::bf16_t *>(vals), size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::maca
