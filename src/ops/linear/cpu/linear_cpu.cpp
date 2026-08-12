#include "linear_cpu.hpp"
#include "../../cpu_common.hpp"

namespace llaisys::ops::cpu {
namespace {

// linear: out[m][n] = Σ_k x[m][k]*w[n][k] + bias[n]（w 形状 (N,K)，即 X@W^T+b）
template <typename T>
void linear_(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, size_t M, size_t K, size_t N) {
    T *o = reinterpret_cast<T *>(out);
    const T *x = reinterpret_cast<const T *>(in);
    const T *w = reinterpret_cast<const T *>(weight);
    const T *b = reinterpret_cast<const T *>(bias);
    for (size_t m = 0; m < M; m++) {
        for (size_t n = 0; n < N; n++) {
            float acc = 0.0f;                      // float 累加，兼容低精度
            for (size_t k = 0; k < K; k++) {
                acc += toFloat(x[m * K + k]) * toFloat(w[n * K + k]);
            }
            if (b) acc += toFloat(b[n]);           // bias 可空
            o[m * N + n] = fromFloat<T>(acc);
        }
    }
}

} // namespace

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t M, size_t K, size_t N) {
    CPU_DISPATCH(type, linear_, out, in, weight, bias, M, K, N);
}

} // namespace llaisys::ops::cpu
