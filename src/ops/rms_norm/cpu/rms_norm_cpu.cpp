#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(
    T *out,
    const T *input,
    const T *weight,
    size_t rows,
    size_t features,
    float eps) {
    // 遍历每一行，计算均方根并进行标准化。注意，每个 Token 必须独立归一化，不能将不同 Token 的数值混合在一起。
    for (size_t row = 0; row < rows; ++row) {
        float square_sum = 0.0f;

        // 计算当前行所有元素的平方和。
        for (size_t col = 0; col < features; ++col) {
            const float value =
                llaisys::utils::cast<float>(
                    input[row * features + col]);

            square_sum += value * value;
        }

        const float mean_square = square_sum / static_cast<float>(features);

        const float inverse_rms = 1.0f / std::sqrt(mean_square + eps);

        // 标准化当前行并乘以对应的权重。
        for (size_t col = 0; col < features; ++col) {
            const float input_value =
                llaisys::utils::cast<float>(
                    input[row * features + col]);

            const float weight_value =
                llaisys::utils::cast<float>(
                    weight[col]);

            out[row * features + col] =
                llaisys::utils::cast<T>(
                    input_value * inverse_rms * weight_value);
        }
    }
}

namespace llaisys::ops::cpu {

void rms_norm(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t rows,
    size_t features,
    float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(input),
            reinterpret_cast<const float *>(weight),
            rows,
            features,
            eps);

    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(input),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            rows,
            features,
            eps);

    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(input),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            rows,
            features,
            eps);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
