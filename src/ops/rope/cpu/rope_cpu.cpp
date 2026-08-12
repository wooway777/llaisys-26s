#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>

template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    size_t half = head_dim / 2;
    for (size_t s = 0; s < seq_len; s++) {
        float pos = static_cast<float>(pos_ids[s]);
        for (size_t h = 0; h < n_heads; h++) {
            size_t base = (s * n_heads + h) * head_dim;
            for (size_t d = 0; d < half; d++) {
                float freq = pos / std::pow(theta, 2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
                float sin_v = std::sin(freq);
                float cos_v = std::cos(freq);
                float a = llaisys::utils::cast<float>(in[base + d]);
                float b = llaisys::utils::cast<float>(in[base + half + d]);
                out[base + d] = llaisys::utils::cast<T>(a * cos_v - b * sin_v);
                out[base + half + d] = llaisys::utils::cast<T>(b * cos_v + a * sin_v);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type,
          size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    const int64_t *pos = reinterpret_cast<const int64_t *>(pos_ids);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), pos, seq_len, n_heads,
                     head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), pos,
                     seq_len, n_heads, head_dim, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), pos,
                     seq_len, n_heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
