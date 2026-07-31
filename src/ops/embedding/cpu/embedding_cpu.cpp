#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>
#include <cstring>

namespace llaisys::ops::cpu {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    size_t num_indices,
    size_t num_embeddings,
    size_t embedding_dim,
    size_t element_size) {
    // index 张量固定使用 Int64。
    const auto *indices = reinterpret_cast<const int64_t *>(index);

    const size_t row_bytes =
        embedding_dim * element_size;

    for (size_t i = 0; i < num_indices; ++i) {
        const int64_t row = indices[i];

        // 防止访问 weight 范围之外的数据。
        CHECK_ARGUMENT(
            row >= 0
                && static_cast<size_t>(row) < num_embeddings,
            "Embedding: index is out of range.");

        // 将 weight 中选中的整行复制到输出。
        std::memcpy(
            out + i * row_bytes,
            weight + static_cast<size_t>(row) * row_bytes,
            row_bytes);
    }
}

} // namespace llaisys::ops::cpu
