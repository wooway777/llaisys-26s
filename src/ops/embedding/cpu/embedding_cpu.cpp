#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>

template <typename T>
void embedding_(
    T *out,
    const int64_t *index,
    const T *weight,
    size_t num_indices,
    size_t embedding_dim,
    size_t vocab_size) {

    // 先串行检查越界（OpenMP 区域内不能安全抛异常）
    for (size_t i = 0; i < num_indices; ++i) {
        int64_t row = index[i];
        if (row < 0 || static_cast<size_t>(row) >= vocab_size) {
            throw std::out_of_range("Embedding index out of range.");
        }
    }

#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(num_indices); ++i) {
        const size_t row = static_cast<size_t>(index[i]);
        std::memcpy(
            out + static_cast<size_t>(i) * embedding_dim,
            weight + row * embedding_dim,
            embedding_dim * sizeof(T)
        );
    }
}

namespace llaisys::ops::cpu {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t num_indices,
    size_t embedding_dim,
    size_t vocab_size) {

    const auto *index_ptr = reinterpret_cast<const int64_t *>(index);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(
            reinterpret_cast<float *>(out),
            index_ptr,
            reinterpret_cast<const float *>(weight),
            num_indices,
            embedding_dim,
            vocab_size
        );

    case LLAISYS_DTYPE_BF16:
        return embedding_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            index_ptr,
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            num_indices,
            embedding_dim,
            vocab_size
        );

    case LLAISYS_DTYPE_F16:
        return embedding_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            index_ptr,
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            num_indices,
            embedding_dim,
            vocab_size
        );

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu