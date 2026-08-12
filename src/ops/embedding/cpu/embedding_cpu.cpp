#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type,
               size_t idx_numel, size_t hidden) {
    size_t row_bytes = hidden * llaisys::utils::dsize(type);
    const int64_t *indices = reinterpret_cast<const int64_t *>(index);
    for (size_t i = 0; i < idx_numel; i++) {
        std::memcpy(out + i * row_bytes, weight + indices[i] * row_bytes, row_bytes);
    }
}
} // namespace llaisys::ops::cpu
