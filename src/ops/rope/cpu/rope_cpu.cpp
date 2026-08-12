#include "rope_cpu.hpp"
#include "../../cpu_common.hpp"
#include <cmath>

namespace llaisys::ops::cpu {
namespace {

// RoPE: 把 head_dim 分成前后两半 (a,b)，按位置 s 和维度对 i 旋转一个角度。
// 角度 = pos[s] / theta^(2i/d)，所有 head 共用同一套 sin/cos。
template <typename T>
void rope_(std::byte *out, const std::byte *in, const std::byte *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    T *o = reinterpret_cast<T *>(out);
    const T *x = reinterpret_cast<const T *>(in);
    const int64_t *pos = reinterpret_cast<const int64_t *>(pos_ids);
    size_t half = head_dim / 2;
    for (size_t s = 0; s < seq_len; s++) {
        for (size_t h = 0; h < n_heads; h++) {
            size_t base = (s * n_heads + h) * head_dim;   // 展平下标
            for (size_t i = 0; i < half; i++) {
                float angle = (float)pos[s] / std::pow(theta, 2.0f * (float)i / (float)head_dim);
                float c = std::cos(angle), sn = std::sin(angle);
                float a = toFloat(x[base + i]), b = toFloat(x[base + i + half]);
                o[base + i] = fromFloat<T>(a * c - b * sn);
                o[base + i + half] = fromFloat<T>(b * c + a * sn);
            }
        }
    }
}

} // namespace

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    CPU_DISPATCH(type, rope_, out, in, pos_ids, seq_len, n_heads, head_dim, theta);
}

} // namespace llaisys::ops::cpu
