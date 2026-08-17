#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const int64_t *index, const std::byte *weight,
               size_t index_size, size_t vocabulary_size, size_t hidden_size, size_t element_size) {
    const size_t row_bytes = hidden_size * element_size;
    for (size_t i = 0; i < index_size; ++i) {
        CHECK_ARGUMENT(index[i] >= 0 && static_cast<size_t>(index[i]) < vocabulary_size,
                       "Embedding: index is out of range.");
        std::memcpy(out + i * row_bytes, weight + static_cast<size_t>(index[i]) * row_bytes, row_bytes);
    }
}
} // namespace llaisys::ops::cpu
