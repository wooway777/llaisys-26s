#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void embedding_(
    T *out,
    const int64_t *index,
    const T *weight,
    size_t index_count,
    size_t vocab_size,
    size_t hidden_size
) {
    for(size_t i = 0; i < index_count; ++i) {
        const int64_t row = index[i];

        CHECK_ARGUMENT(
            row >= 0 && static_cast<size_t>(row) < vocab_size,
            "Embedding index is out of range."
        );

        const size_t weight_row_offset = 
            static_cast<size_t>(row) * hidden_size;

        const size_t out_row_offset =
            static_cast<size_t>(i) * hidden_size;
            
        for(size_t j = 0; j < hidden_size; ++j) {
            out[out_row_offset + j] = weight[weight_row_offset + j];
        }
    }
}

namespace llaisys::ops::cpu {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t index_count,
    size_t vocab_size,
    size_t hidden_size
) {
    const auto *index_data
        = reinterpret_cast<const int64_t *>(index);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return embedding_(
            reinterpret_cast<float *>(out),
            index_data,
            reinterpret_cast<const float *>(weight),
            index_count,
            vocab_size,
            hidden_size
        );

    case LLAISYS_DTYPE_F16:
        return embedding_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            index_data,
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            index_count,
            vocab_size,
            hidden_size
        );

    case LLAISYS_DTYPE_BF16:
        return embedding_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            index_data,
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            index_count,
            vocab_size,
            hidden_size
        );

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu