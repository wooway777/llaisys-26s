#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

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

    for (size_t token = 0; token < seq_len; ++token) {
        const float position = static_cast<float>(pos_ids[token]);

        for (size_t j = 0; j < half_dim; ++j) {
            const float exponent = 2.0f * static_cast<float>(j)
                                 / static_cast<float>(head_dim);

            const float angle = position / std::pow(theta, exponent);

            const float cos_value = std::cos(angle);
            const float sin_value = std::sin(angle);

            for (size_t head = 0; head < num_heads; ++head) {
                const size_t vector_offset = (token * num_heads + head) * head_dim;

                const size_t a_offset = vector_offset + j;
                const size_t b_offset = vector_offset + half_dim + j;

                const float a = llaisys::utils::cast<float>(in[a_offset]);
                const float b = llaisys::utils::cast<float>(in[b_offset]);

                const float rotated_a = a * cos_value - b * sin_value;
                const float rotated_b = b * cos_value + a * sin_value;

                out[a_offset] = llaisys::utils::cast<T>(rotated_a);
                out[b_offset] = llaisys::utils::cast<T>(rotated_b);
            }
        }
    }
}

namespace llaisys::ops::cpu {

void rope(
    std::byte *out,
    const std::byte *in,
    const std::byte *pos_ids,
    llaisysDataType_t dtype,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {
    const auto *positions = reinterpret_cast<const int64_t *>(pos_ids);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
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

    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu