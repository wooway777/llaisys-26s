#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids,
           size_t sequence_length, size_t heads, size_t head_dim, float theta) {
    const size_t half_dim = head_dim / 2;
    for (size_t seq = 0; seq < sequence_length; seq++) {
        const float position = static_cast<float>(pos_ids[seq]);
        for (size_t head = 0; head < heads; head++) {
            const size_t base = (seq * heads + head) * head_dim;
            for (size_t i = 0; i < half_dim; i++) {
                const float first = llaisys::utils::cast<float>(in[base + i]);
                const float second = llaisys::utils::cast<float>(in[base + half_dim + i]);
                const float exponent = 2.0f * static_cast<float>(i) / static_cast<float>(head_dim);
                const float angle = position / std::pow(theta, exponent);
                const float sine = std::sin(angle);
                const float cosine = std::cos(angle);
                out[base + i] = llaisys::utils::cast<T>(first * cosine - second * sine);
                out[base + half_dim + i] = llaisys::utils::cast<T>(second * cosine + first * sine);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, size_t sequence_length, size_t heads,
          size_t head_dim, float theta) {
    const auto *positions = reinterpret_cast<const int64_t *>(pos_ids);
    switch (dtype) {
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in), positions,
                     sequence_length, heads, head_dim, theta);
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), positions,
                     sequence_length, heads, head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in), positions,
                     sequence_length, heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
