#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               size_t index_count, size_t vocab_size, size_t embedding_dim,
               size_t element_size) {
    const auto *indices = reinterpret_cast<const int64_t *>(index);
    const size_t row_bytes = embedding_dim * element_size;

    for (size_t row = 0; row < index_count; row++) {
        const int64_t index_value = indices[row];
        CHECK_ARGUMENT(index_value >= 0 && static_cast<size_t>(index_value) < vocab_size,
                       "embedding: index out of range");
        std::memcpy(out + row * row_bytes,
                    weight + static_cast<size_t>(index_value) * row_bytes,
                    row_bytes);
    }
}
} // namespace llaisys::ops::cpu
