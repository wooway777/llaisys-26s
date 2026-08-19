#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace llaisys::ops::cpu {

template <typename T>
void linear_(T *out, const T *in, const T *weight, const T *bias,
             size_t M, size_t K, size_t N) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t m = 0; m < M; m++) {
        for (size_t n = 0; n < N; n++) {
            const T *x = in + m * K;
            const T *w = weight + n * K;
            // Accumulate in float for low-precision types to keep accuracy.
            float acc = 0.f;
            for (size_t k = 0; k < K; k++) {
                acc += llaisys::utils::cast<float>(x[k]) * llaisys::utils::cast<float>(w[k]);
            }
            if (bias != nullptr) {
                acc += llaisys::utils::cast<float>(bias[n]);
            }
            out[m * N + n] = llaisys::utils::cast<T>(acc);
        }
    }
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type,
            size_t M, size_t K, size_t N) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out),
                       reinterpret_cast<const float *>(in),
                       reinterpret_cast<const float *>(weight),
                       reinterpret_cast<const float *>(bias), M, K, N);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out),
                       reinterpret_cast<const llaisys::bf16_t *>(in),
                       reinterpret_cast<const llaisys::bf16_t *>(weight),
                       reinterpret_cast<const llaisys::bf16_t *>(bias), M, K, N);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out),
                       reinterpret_cast<const llaisys::fp16_t *>(in),
                       reinterpret_cast<const llaisys::fp16_t *>(weight),
                       reinterpret_cast<const llaisys::fp16_t *>(bias), M, K, N);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
