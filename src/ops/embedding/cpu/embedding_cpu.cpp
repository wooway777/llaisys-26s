#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

template <typename T>
void embedding_(T *out, const int64_t *index, const T *weight,
                size_t idx_len, size_t weight_cols) {
    for (size_t i = 0; i < idx_len; i++) {
        int64_t row = index[i];
        const T *src_row = weight + row * weight_cols;
        T *dst_row = out + i * weight_cols;
        std::memcpy(dst_row, src_row, weight_cols * sizeof(T));
    }
}

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t idx_type, llaisysDataType_t weight_type,
               size_t idx_len, size_t weight_cols) {
    const auto *idx_ptr = reinterpret_cast<const int64_t *>(index);

    switch (weight_type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(reinterpret_cast<float *>(out), idx_ptr,
                          reinterpret_cast<const float *>(weight),
                          idx_len, weight_cols);
    case LLAISYS_DTYPE_F16:
        return embedding_(reinterpret_cast<fp16_t *>(out), idx_ptr,
                          reinterpret_cast<const fp16_t *>(weight),
                          idx_len, weight_cols);
    case LLAISYS_DTYPE_BF16:
        return embedding_(reinterpret_cast<bf16_t *>(out), idx_ptr,
                          reinterpret_cast<const bf16_t *>(weight),
                          idx_len, weight_cols);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(weight_type);
    }
}
} // namespace llaisys::ops::cpu
