#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t dtype, size_t num_index, size_t dim) {
    // Pure data movement: copy the idx-th row of weight into the i-th row of
    // out, so no arithmetic and no dtype dispatch is needed.
    const size_t esize = utils::dsize(dtype);
    const size_t row_bytes = dim * esize;
    const int64_t *idx = reinterpret_cast<const int64_t *>(index);
    for (size_t i = 0; i < num_index; i++) {
        std::memcpy(out + i * row_bytes, weight + static_cast<size_t>(idx[i]) * row_bytes, row_bytes);
    }
}
} // namespace llaisys::ops::cpu
