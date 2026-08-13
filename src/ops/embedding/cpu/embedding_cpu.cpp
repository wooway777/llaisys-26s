#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>
#include <stdexcept>

namespace llaisys::ops::cpu {

template <typename T>
void embedding_(T *out, const T *weight, const std::byte *index,
                llaisysDataType_t index_type, size_t num_indices,
                size_t num_embeddings, size_t embedding_dim) {
    for (size_t i = 0; i < num_indices; i++) {
        int64_t idx;
        switch (index_type) {
        case LLAISYS_DTYPE_I32: {
            const auto *data = reinterpret_cast<const int32_t *>(index);
            idx = static_cast<int64_t>(data[i]);
            break;
        }
        case LLAISYS_DTYPE_I64: {
            const auto *data = reinterpret_cast<const int64_t *>(index);
            idx = data[i];
            break;
        }
        case LLAISYS_DTYPE_U32: {
            const auto *data = reinterpret_cast<const uint32_t *>(index);
            idx = static_cast<int64_t>(data[i]);
            break;
        }
        case LLAISYS_DTYPE_U64: {
            const auto *data = reinterpret_cast<const uint64_t *>(index);
            idx = static_cast<int64_t>(data[i]);
            break;
        }
        default:
            throw std::runtime_error(
                "Embedding: index tensor must be integer type (i32, i64, u32, u64).");
        }

        if (idx < 0 || idx >= static_cast<int64_t>(num_embeddings)) {
            throw std::out_of_range(
                "Embedding: index out of range: " + std::to_string(idx) +
                " (num_embeddings=" + std::to_string(num_embeddings) + ")");
        }

        std::memcpy(out + i * embedding_dim, weight + idx * embedding_dim,
                    embedding_dim * sizeof(T));
    }
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t index_type, llaisysDataType_t weight_type,
               size_t num_indices, size_t num_embeddings, size_t embedding_dim) {
    switch (weight_type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(reinterpret_cast<float *>(out),
                          reinterpret_cast<const float *>(weight), index,
                          index_type, num_indices, num_embeddings, embedding_dim);
    case LLAISYS_DTYPE_BF16:
        return embedding_(reinterpret_cast<llaisys::bf16_t *>(out),
                          reinterpret_cast<const llaisys::bf16_t *>(weight), index,
                          index_type, num_indices, num_embeddings, embedding_dim);
    case LLAISYS_DTYPE_F16:
        return embedding_(reinterpret_cast<llaisys::fp16_t *>(out),
                          reinterpret_cast<const llaisys::fp16_t *>(weight), index,
                          index_type, num_indices, num_embeddings, embedding_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(weight_type);
    }
}

} // namespace llaisys::ops::cpu
