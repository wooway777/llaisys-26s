#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {

template <typename T>
void rope_(T *out,
           const T *in,
           const int64_t *pos_ids,
           size_t sequence_length,
           size_t heads,
           size_t head_dimension,
           float theta) {
    const size_t half_dimension = head_dimension / 2;
    for (size_t token = 0; token < sequence_length; ++token) {
        for (size_t head = 0; head < heads; ++head) {
            const size_t vector_offset =
                (token * heads + head) * head_dimension;
            for (size_t i = 0; i < half_dimension; ++i) {
                const float exponent =
                    2.0f * static_cast<float>(i)
                    / static_cast<float>(head_dimension);
                const float angle =
                    static_cast<float>(pos_ids[token]) / std::pow(theta, exponent);
                const float sine = std::sin(angle);
                const float cosine = std::cos(angle);
                const float a =
                    llaisys::utils::cast<float>(in[vector_offset + i]);
                const float b = llaisys::utils::cast<float>(
                    in[vector_offset + half_dimension + i]);
                out[vector_offset + i] =
                    llaisys::utils::cast<T>(a * cosine - b * sine);
                out[vector_offset + half_dimension + i] =
                    llaisys::utils::cast<T>(b * cosine + a * sine);
            }
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {
void rope(std::byte *out,
          const std::byte *in,
          const int64_t *pos_ids,
          llaisysDataType_t dtype,
          size_t sequence_length,
          size_t heads,
          size_t head_dimension,
          float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     pos_ids, sequence_length, heads, head_dimension, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<fp16_t *>(out),
                     reinterpret_cast<const fp16_t *>(in),
                     pos_ids, sequence_length, heads, head_dimension, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<bf16_t *>(out),
                     reinterpret_cast<const bf16_t *>(in),
                     pos_ids, sequence_length, heads, head_dimension, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
