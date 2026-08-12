#include "rms_norm_cpu.hpp"
#include "../../cpu_common.hpp"
#include <cmath>

namespace llaisys::ops::cpu {
namespace {

// RMSNorm: out = x * w * rsqrt(mean(x^2)+eps)，逐行归一化
template <typename T>
void rms_norm_(std::byte *out, const std::byte *in, const std::byte *weight, size_t rows, size_t cols, float eps) {
    T *o = reinterpret_cast<T *>(out);
    const T *x = reinterpret_cast<const T *>(in);
    const T *w = reinterpret_cast<const T *>(weight);
    for (size_t i = 0; i < rows; i++) {
        float sum_sq = 0.0f;
        for (size_t j = 0; j < cols; j++) {          // 第一遍：累加平方
            float v = toFloat(x[i * cols + j]);
            sum_sq += v * v;
        }
        float rstd = 1.0f / std::sqrt(sum_sq / (float)cols + eps);
        for (size_t j = 0; j < cols; j++) {          // 第二遍：归一化并乘权重
            o[i * cols + j] = fromFloat<T>(toFloat(x[i * cols + j]) * toFloat(w[j]) * rstd);
        }
    }
}

} // namespace

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t cols, float eps) {
    CPU_DISPATCH(type, rms_norm_, out, in, weight, rows, cols, eps);
}

} // namespace llaisys::ops::cpu
