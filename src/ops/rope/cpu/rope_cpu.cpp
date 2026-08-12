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
    size_t n_heads,
    size_t head_dim,
    float theta) {
    const size_t half_dim = head_dim / 2;

    for (size_t seq = 0; seq < seq_len; ++seq) {
        const float position = static_cast<float>(pos_ids[seq]);

        for (size_t head = 0; head < n_heads; ++head) {
            const size_t base = (seq * n_heads + head) * head_dim;

            for (size_t j = 0; j < half_dim; ++j) {
                const float exponent =
                    static_cast<float>(2 * j) / static_cast<float>(head_dim);
                const float angle = position / std::pow(theta, exponent);
                const float sin_value = std::sin(angle);
                const float cos_value = std::cos(angle);

                const float a = llaisys::utils::cast<float>(in[base + j]);
                const float b = llaisys::utils::cast<float>(in[base + half_dim + j]);

                out[base + j] = llaisys::utils::cast<T>(a * cos_value - b * sin_value);
                out[base + half_dim + j] = llaisys::utils::cast<T>(b * cos_value + a * sin_value);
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
    size_t n_heads,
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
            n_heads,
            head_dim,
            theta);
    case LLAISYS_DTYPE_F16:
        return rope_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            positions,
            seq_len,
            n_heads,
            head_dim,
            theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            positions,
            seq_len,
            n_heads,
            head_dim,
            theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu