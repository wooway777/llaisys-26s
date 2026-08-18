#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>

template <typename T>
void rope_(
    T *out,
    const T *input,
    const int64_t *pos_ids,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {
    const size_t half_dim = head_dim / 2;

    for (size_t seq = 0; seq < seq_len; ++seq) {
        const float position = static_cast<float>(pos_ids[seq]);

        for (size_t j = 0; j < half_dim; ++j) {
            // angle = position / theta^(2j / head_dim)
            const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);

            const float angle = position / std::pow(theta, exponent);

            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);

            for (size_t head = 0; head < num_heads; ++head) {
                const size_t base = (seq * num_heads + head) * head_dim;

                const size_t first = base + j;
                const size_t second = base + half_dim + j;

                const float a = llaisys::utils::cast<float>(input[first]);

                const float b = llaisys::utils::cast<float>(input[second]);

                // 旋转前后两个半区中的对应元素。
                out[first] = llaisys::utils::cast<T>(a * cosine - b * sine);

                out[second] = llaisys::utils::cast<T>(b * cosine + a * sine);
            }
        }
    }
}

namespace llaisys::ops::cpu {

void rope(
    std::byte *out,
    const std::byte *input,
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
            reinterpret_cast<const float *>(input),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);

    case LLAISYS_DTYPE_F16:
        return rope_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(input),
            positions,
            seq_len,
            num_heads,
            head_dim,
            theta);

    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(input),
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
