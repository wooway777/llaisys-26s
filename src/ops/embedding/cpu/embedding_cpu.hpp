#pragma once

#include <cstddef>
#include <cstdint>

namespace llaisys::ops::cpu{

    void embedding(
        std::byte *out, 
        const std::byte *index, 
        const std::byte *weight,
        size_t index_numel,
        size_t vocab_size,
        size_t embedding_dim, 
        size_t element_size
    );
}
