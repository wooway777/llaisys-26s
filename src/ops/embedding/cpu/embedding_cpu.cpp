#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void embedding_(T *out, const int64_t *index, const T *weight, size_t n, size_t d) {
    if (n == 0) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        int64_t idx = index[i];
        const T *src = weight + idx * static_cast<int64_t>(d);
        T *dst = out + i * d;
        for (size_t j = 0; j < d; ++j) {
            dst[j] = src[j];
        }
    }
}

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t n, size_t d) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(reinterpret_cast<float *>(out), reinterpret_cast<const int64_t *>(index),
                          reinterpret_cast<const float *>(weight), n, d);
    case LLAISYS_DTYPE_BF16:
        return embedding_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const int64_t *>(index),
                          reinterpret_cast<const llaisys::bf16_t *>(weight), n, d);
    case LLAISYS_DTYPE_F16:
        return embedding_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const int64_t *>(index),
                          reinterpret_cast<const llaisys::fp16_t *>(weight), n, d);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
