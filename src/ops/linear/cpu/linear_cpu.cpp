#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t batch_size,
    size_t in_features,
    size_t out_features) {

#pragma omp parallel for
    for (int64_t idx = 0; idx < static_cast<int64_t>(batch_size * out_features); ++idx) {
        const size_t batch = static_cast<size_t>(idx) / out_features;
        const size_t out_feature = static_cast<size_t>(idx) % out_features;
        const T *in_row = in + batch * in_features;
        T *out_row = out + batch * out_features;

        {
            const T *weight_row = weight + out_feature * in_features;
            float value = bias == nullptr
                              ? 0.0f
                              : llaisys::utils::cast<float>(bias[out_feature]);

            for (size_t in_feature = 0; in_feature < in_features; ++in_feature) {
                value += llaisys::utils::cast<float>(in_row[in_feature])
                         * llaisys::utils::cast<float>(weight_row[in_feature]);
            }

            out_row[out_feature] = llaisys::utils::cast<T>(value);
        }
    }
}

namespace llaisys::ops::cpu {
void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t batch_size,
    size_t in_features,
    size_t out_features) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            batch_size,
            in_features,
            out_features);
    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            batch_size,
            in_features,
            out_features);
    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            batch_size,
            in_features,
            out_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
