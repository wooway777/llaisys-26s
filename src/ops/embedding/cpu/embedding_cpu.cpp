#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void embedding(std::byte *out,
               const int64_t *index,
               const std::byte *weight,
               size_t index_count,
               size_t weight_rows,
               size_t row_bytes) {
    for (size_t i = 0; i < index_count; ++i) {
        CHECK_ARGUMENT(index[i] >= 0
                           && static_cast<size_t>(index[i]) < weight_rows,
                       "Embedding index is out of range");
        std::memcpy(out + i * row_bytes,
                    weight + static_cast<size_t>(index[i]) * row_bytes,
                    row_bytes);
    }
}
} // namespace llaisys::ops::cpu
