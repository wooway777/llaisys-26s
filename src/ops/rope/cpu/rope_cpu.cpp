#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <vector>

namespace llaisys::ops::cpu {
template <typename T>
static void rope_(T *out, const T *in, const int64_t *pos_ids,
                  size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    const size_t half_dim = head_dim / 2;
    std::vector<float> frequency_divisor(half_dim);
    for (size_t j = 0; j < half_dim; ++j) {
        const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        frequency_divisor[j] = std::pow(theta, exponent);
    }
    for (size_t token = 0; token < seq_len; ++token) {
        for (size_t j = 0; j < half_dim; ++j) {
            // Keep the same operation order as the PyTorch reference:
            // positions / (theta ** (2 * i / head_dim)). Multiplying by a
            // precomputed reciprocal is mathematically equivalent, but its
            // float32 rounding error is large enough to fail the RoPE test at
            // high positions.
            const float angle = static_cast<float>(pos_ids[token]) / frequency_divisor[j];
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            for (size_t head = 0; head < num_heads; ++head) {
                const size_t base = (token * num_heads + head) * head_dim;
                const float first = utils::cast<float>(in[base + j]);
                const float second = utils::cast<float>(in[base + half_dim + j]);
                out[base + j] = utils::cast<T>(first * cosine - second * sine);
                out[base + half_dim + j] = utils::cast<T>(second * cosine + first * sine);
            }
        }
    }
}

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          llaisysDataType_t dtype, size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), pos_ids,
                     seq_len, num_heads, head_dim, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in), pos_ids,
                     seq_len, num_heads, head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in), pos_ids,
                     seq_len, num_heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
