#include "linear_cpu.hpp"

#include "../../../utils.hpp"

// 计算 out = input * weight^T + bias。
template <typename T>
void linear_(
    T *out,
    const T *input,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    for (size_t row = 0; row < rows; ++row) {
        for (size_t out_col = 0; out_col < out_features; ++out_col) {
            // bias 为空时从 0 开始累加。
            float sum = bias == nullptr ? 0.0f : llaisys::utils::cast<float>(bias[out_col]);

            // weight 未转置，因此按 weight[out_col, k] 读取。
            for (size_t k = 0; k < in_features; ++k) {
                const float input_value =
                    llaisys::utils::cast<float>(
                        input[row * in_features + k]);

                const float weight_value =
                    llaisys::utils::cast<float>(
                        weight[out_col * in_features + k]);

                sum += input_value * weight_value;
            }

            out[row * out_features + out_col] = llaisys::utils::cast<T>(sum);
        }
    }
}

namespace llaisys::ops::cpu {

void linear(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(input),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(input),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(input),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows,
            in_features,
            out_features);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
