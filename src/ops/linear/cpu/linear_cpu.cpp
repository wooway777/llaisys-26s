#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(T *out,const T *input,const T *weight,const T *bias,size_t M,size_t N,size_t K) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;

            if (bias != nullptr) {
                sum = llaisys::utils::cast<float>(bias[j]);
            }

            for (size_t k = 0; k < K; ++k) {
                float input_value =
                    llaisys::utils::cast<float>(
                        input[i * K + k]);

                float weight_value =
                    llaisys::utils::cast<float>(
                        weight[j * K + k]);

                sum += input_value * weight_value;
            }

            out[i * N + j] =
                llaisys::utils::cast<T>(sum);
        }
    }
}
namespace llaisys::ops::cpu {
    void linear(std::byte *out,const std::byte *input,const std::byte *weight,const std::byte *bias,llaisysDataType_t type,size_t M,size_t N,size_t K) {
        switch (type) {
        case LLAISYS_DTYPE_F32:
            return linear_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(input),
                           reinterpret_cast<const float *>(weight), bias ? reinterpret_cast<const float *>(bias) : nullptr, M, N, K);
        case LLAISYS_DTYPE_BF16:
            return linear_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(input),
                           reinterpret_cast<const bf16_t *>(weight), bias ? reinterpret_cast<const bf16_t *>(bias) : nullptr, M, N, K);
        case LLAISYS_DTYPE_F16:
            return linear_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(input),
                           reinterpret_cast<const fp16_t *>(weight), bias ? reinterpret_cast<const fp16_t *>(bias) : nullptr, M, N, K);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
}