#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>

template <typename T>
void embedding_(T *out, const int64_t *index, const T *weight, size_t index_len, size_t hidden_size) {
    for (size_t i = 0; i < index_len; ++i) {
        int64_t row = index[i];

        for (size_t j = 0; j < hidden_size; ++j) {
            out[i * hidden_size + j] = weight[static_cast<size_t>(row) * hidden_size + j];
        }
    }
}

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t index_len, size_t hidden_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const float *>(weight),
            index_len,
            hidden_size);
    case LLAISYS_DTYPE_F16:
        return embedding_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            index_len,
            hidden_size);
    case LLAISYS_DTYPE_BF16:
        return embedding_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            index_len,
            hidden_size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu