#pragma once

#include <cstddef>

namespace llaisys::ops::iluvatar {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    size_t num_indices,
    size_t num_embeddings,
    size_t embedding_dim,
    size_t element_size);

} // namespace llaisys::ops::iluvatar
