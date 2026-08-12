#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

namespace {
template <typename T>
void embedding_(T *out, const int64_t *index, const T *weight, size_t n, size_t hidden) {
    for (size_t i = 0; i < n; ++i) {
        size_t row = static_cast<size_t>(index[i]);

        for (size_t j = 0; j < hidden; ++j) {
            out[i * hidden + j] = weight[row * hidden + j];
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t n,
    size_t hidden) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return embedding_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const float *>(weight),
            n,
            hidden);

    case LLAISYS_DTYPE_F16:
        return embedding_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            n,
            hidden);

    case LLAISYS_DTYPE_BF16:
        return embedding_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            n,
            hidden);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu