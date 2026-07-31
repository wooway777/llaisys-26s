#include "rms_norm_cpu.hpp"
#include "../../../utils.hpp"
#include <cmath>
#include <vector>

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, size_t M, size_t K, float eps) {
    // 将输入和权重复制到 FP32 向量，并清理 NaN/Inf
    std::vector<float> clean_in(M * K);
    std::vector<float> clean_weight(K);

    for (size_t i = 0; i < M * K; ++i) {
        float v = llaisys::utils::cast<float>(in[i]);
        if (std::isnan(v) || std::isinf(v)) {
            v = 0.0f;
        }
        clean_in[i] = v;
    }
    for (size_t k = 0; k < K; ++k) {
        float w = llaisys::utils::cast<float>(weight[k]);
        if (std::isnan(w) || std::isinf(w)) {
            w = 1.0f;
        }
        clean_weight[k] = w;
    }

    for (size_t m = 0; m < M; ++m) {
        float sum_sq = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            float val = clean_in[m * K + k];
            sum_sq += val * val;
        }
        float rms = std::sqrt(sum_sq / static_cast<float>(K) + eps);
        for (size_t k = 0; k < K; ++k) {
            float val = clean_in[m * K + k];
            float w = clean_weight[k];
            float result = (val / rms) * w;
            if (std::isnan(result) || std::isinf(result)) {
                result = 0.0f;
            }
            out[m * K + k] = llaisys::utils::cast<T>(result);
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t M, size_t K, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight),
                         M, K, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out),
                         reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight),
                         M, K, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out),
                         reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight),
                         M, K, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu