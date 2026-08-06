// 算子定义：把每个头的 head_dim 维向量切成两半 [a, b]（各 head_dim/2 长），
// 对第 j 对特征按 token 位置做 2D 旋转（角度 phi），配对方式为"前半第 j 个 ↔ 后半第 j 个"：
//   phi = pos_ids[s] / theta^(2j/head_dim)
//   a'  = a*cos(phi) - b*sin(phi)
//   b'  = b*cos(phi) + a*sin(phi)
// 对每个 token s、每个头 h、每个特征对 j：
//   a = in[s, h, j]
//   b = in[s, h, j + head_dim/2]
//   out[s, h, j]             = a*cos(phi) - b*sin(phi)
//   out[s, h, j + head_dim/2] = b*cos(phi) + a*sin(phi)
//
// 注意不要漏掉注意力头的遍历循环。
// 频率项只依赖 pair 索引 j（与位置无关），预先算好 freq[j] = theta^(2j/head_dim)，
// 位置每变化一次只需 phi = pos / freq[j]，省掉循环内的 pow。
// 必须用"除法"而非"乘倒数"
// 直接除法：pos / freq[j] 是一次浮点除法运算，只产生 1 次舍入误差。
// 倒数再乘：先算 inv_freq = 1.0f / freq[j]（第 1 次舍入），再算 pos * inv_freq（第 2 次舍入），总共引入两次独立舍入误差。
// 每一次浮点运算都会把结果舍入到当前精度能表示的最近值，多一步运算就多一份偏差。
// 除法与 torch 参考实现逐位对齐。

#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {
template <typename T>
void rope_(T *out,
           const T *in,
           const int64_t *pos_ids,
           float theta,
           size_t seqlen,
           size_t n_kv_head,
           size_t head_dim) {
    const size_t half = head_dim / 2;

    // 预计算每对的频率：freq[j] = theta^(2j/head_dim)，phi = pos / freq[j]。
    // 与 torch 参考 test/ops/rope.py 的 freqs = positions / (theta ** (2*i/head_dim)) 逐位对齐。
    std::vector<float> freq(half);
    for (size_t j = 0; j < half; j++) {
        const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        freq[j] = std::pow(theta, exponent);
    }

    for (size_t s = 0; s < seqlen; s++) {
        const float pos = static_cast<float>(pos_ids[s]);
        for (size_t h = 0; h < n_kv_head; h++) {
            // 3D 连续张量 [seqlen, n_kv_head, head_dim] 的扁平基址
            const size_t base = s * n_kv_head * head_dim + h * head_dim;
            for (size_t j = 0; j < half; j++) {
                const float phi = pos / freq[j];
                const float cos_phi = std::cos(phi);
                const float sin_phi = std::sin(phi);
                const float a = llaisys::utils::cast<float>(in[base + j]);
                const float b = llaisys::utils::cast<float>(in[base + j + half]);
                out[base + j] = llaisys::utils::cast<T>(a * cos_phi - b * sin_phi);
                out[base + j + half] = llaisys::utils::cast<T>(b * cos_phi + a * sin_phi);
            }
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void rope(std::byte *out,
          const std::byte *in,
          const std::byte *pos_ids,
          llaisysDataType_t dtype,
          float theta,
          size_t seqlen,
          size_t n_kv_head,
          size_t head_dim) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     theta, seqlen, n_kv_head, head_dim);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out),
                     reinterpret_cast<const llaisys::fp16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     theta, seqlen, n_kv_head, head_dim);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out),
                     reinterpret_cast<const llaisys::bf16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     theta, seqlen, n_kv_head, head_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu