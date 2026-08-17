#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include<cstring>

namespace llaisys::ops ::cpu{
    void embedding(
        std::byte *out, 
        const std::byte *index, 
        const std::byte *weight,
        size_t index_numel,
        size_t vocab_size,
        size_t embedding_dim, 
        size_t element_size
    ){
        const size_t row_byte = embedding_dim * element_size;

        for(size_t i=0;i<index_numel;i++)
        {
            const size_t row = size_t(index[i]);

            CHECK_ARGUMENT(
                row >= 0 && row < vocab_size,
                "embedding: index is out of range"
            );

            std::memcpy(
                out + i * row_byte,
                weight + row * row_byte,
                row_byte
            );
        }
    }
}