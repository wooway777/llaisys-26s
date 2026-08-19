#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>

template <typename T>
void rope_(
    T *out,
    const T *in,
    const int64_t *pos_ids,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {

    const size_t half_dim = head_dim / 2;

#pragma omp parallel for
    for (int64_t sh = 0; sh < static_cast<int64_t>(seq_len * num_heads); ++sh) {
        const size_t seq = static_cast<size_t>(sh) / num_heads;
        const size_t head = static_cast<size_t>(sh) % num_heads;
        const float position = static_cast<float>(pos_ids[seq]);
        const size_t vector_offset = (seq * num_heads + head) * head_dim;

        for (size_t dim = 0; dim < half_dim; ++dim) {
                const float exponent = 2.0f * static_cast<float>(dim)
                                       / static_cast<float>(head_dim);
                const float angle = position / std::pow(theta, exponent);
                const float sin_value = std::sin(angle);
                const float cos_value = std::cos(angle);
                const float a = llaisys::utils::cast<float>(in[vector_offset + dim]);
                const float b = llaisys::utils::cast<float>(in[vector_offset + half_dim + dim]);

                out[vector_offset + dim] = llaisys::utils::cast<T>(a * cos_value - b * sin_value);
                out[vector_offset + half_dim + dim] = llaisys::utils::cast<T>(b * cos_value + a * sin_value);
            }
    }
}

namespace llaisys::ops::cpu {
void rope(
    std::byte *out,
    const std::byte *in,
    const std::byte *pos_ids,
    llaisysDataType_t type,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {

    const auto *positions = reinterpret_cast<const int64_t *>(pos_ids);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);
    case LLAISYS_DTYPE_F16:
        return rope_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
