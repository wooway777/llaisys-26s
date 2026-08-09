#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {
template <typename T>
void rope_(
    T *out,
    const T *in,
    const int64_t *pos_ids,
    size_t seq_len,
    size_t n_head,
    size_t head_dim,
    float theta) {
    size_t half_dim = head_dim / 2;

    for (size_t s = 0; s < seq_len; ++s) {
        float pos = static_cast<float>(pos_ids[s]);

        for (size_t h = 0; h < n_head; ++h) {
            size_t base = (s * n_head + h) * head_dim;

            for (size_t j = 0; j < half_dim; ++j) {
                float a = llaisys::utils::cast<float>(in[base + j]);
                float b = llaisys::utils::cast<float>(in[base + half_dim + j]);

                float exponent =
                    2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
                float phi = pos / std::pow(theta, exponent);

                float c = std::cos(phi);
                float sn = std::sin(phi);

                float out_a = a * c - b * sn;
                float out_b = b * c + a * sn;

                out[base + j] = llaisys::utils::cast<T>(out_a);
                out[base + half_dim + j] = llaisys::utils::cast<T>(out_b);
            }
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void rope(
    std::byte *out,
    const std::byte *in,
    const std::byte *pos_ids,
    llaisysDataType_t dtype,
    size_t seq_len,
    size_t n_head,
    size_t head_dim,
    float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            seq_len,
            n_head,
            head_dim,
            theta);

    case LLAISYS_DTYPE_F16:
        return rope_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            seq_len,
            n_head,
            head_dim,
            theta);

    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            seq_len,
            n_head,
            head_dim,
            theta);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu