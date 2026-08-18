#include "self_attention_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

#include <stdexcept>

// 独立 ivcore 实现：每个线程处理一个 (i, head) 的注意力输出。
// 用 online softmax（flash attention 思路）单遍扫描，维护 running max/sum，
// 避免为整个 total_len 的 scores 分配显存/大数组。
// 类型分支经 IO 模板在编译期消除，内层 dot / acc 循环不再逐元素判类型。
// Qwen2 的 dh=128，测试里 dv 更小；这里给足 256 的上限。

namespace llaisys::ops::ivcore {

constexpr int kMaxDv = 256;

template <typename IO>
__device__ __forceinline__ void self_attention_tmpl(std::byte *__restrict__ out,
                                                    const std::byte *__restrict__ q,
                                                    const std::byte *__restrict__ k,
                                                    const std::byte *__restrict__ v,
                                                    float scale, size_t seq_len, size_t n_head,
                                                    size_t n_kv_head, size_t total_len, size_t d,
                                                    size_t dv) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = seq_len * n_head;
    if (id >= total) {
        return;
    }
    const size_t i = id / n_head, h = id % n_head;
    const size_t kv_h = h / (n_head / n_kv_head); // GQA：kv 头被 repeat 个查询头共享
    const int64_t kv_offset = static_cast<int64_t>(total_len) - static_cast<int64_t>(seq_len);
    const std::byte *qi = q + (i * n_head + h) * d * esize(IO::kType);

    float m = -__int_as_float(0x7f800000);
    float l = 0.0f;
    float acc[kMaxDv];

    // 因果掩码：s 递增，一旦超过 i + kv_offset 之后全部被掩，直接 break
    for (size_t s = 0; s < total_len; s++) {
        if (static_cast<int64_t>(s) > static_cast<int64_t>(i) + kv_offset) {
            break;
        }
        const std::byte *ks = k + (s * n_kv_head + kv_h) * d * esize(IO::kType);
        float dot = 0.0f;
        for (size_t j = 0; j < d; j++) {
            dot += IO::ld(qi, j) * IO::ld(ks, j);
        }
        dot *= scale;

        const float m_new = fmaxf(m, dot);
        const float alpha = expf(m - m_new);
        const float beta = expf(dot - m_new);
        const std::byte *vs = v + (s * n_kv_head + kv_h) * dv * esize(IO::kType);
        for (size_t j = 0; j < dv; j++) {
            acc[j] = acc[j] * alpha + beta * IO::ld(vs, j);
        }
        l = l * alpha + beta;
        m = m_new;
    }

    // 正常情况 l > 0；兜底防除零
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    std::byte *oi = out + (i * n_head + h) * dv * esize(IO::kType);
    for (size_t j = 0; j < dv; j++) {
        IO::st(oi, j, acc[j] * inv_l);
    }
}

__global__ void self_attention_f32_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ q,
                                          const std::byte *__restrict__ k, const std::byte *__restrict__ v,
                                          float scale, size_t seq_len, size_t n_head,
                                          size_t n_kv_head, size_t total_len, size_t d, size_t dv) {
    self_attention_tmpl<F32IO>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
}

__global__ void self_attention_bf16_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ q,
                                           const std::byte *__restrict__ k, const std::byte *__restrict__ v,
                                           float scale, size_t seq_len, size_t n_head,
                                           size_t n_kv_head, size_t total_len, size_t d, size_t dv) {
    self_attention_tmpl<BF16IO>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
}

__global__ void self_attention_f16_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ q,
                                          const std::byte *__restrict__ k, const std::byte *__restrict__ v,
                                          float scale, size_t seq_len, size_t n_head,
                                          size_t n_kv_head, size_t total_len, size_t d, size_t dv) {
    self_attention_tmpl<F16IO>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
}

void self_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t type, float scale, size_t seq_len, size_t n_head, size_t n_kv_head,
                    size_t total_len, size_t d, size_t dv) {
    if (dv > kMaxDv) {
        throw std::invalid_argument("self_attention: dv exceeds kernel capacity");
    }
    const size_t total = seq_len * n_head;
    const size_t need = (total + kBlock - 1) / kBlock;
    const size_t grid = need < kMaxGrid ? need : kMaxGrid;
    const unsigned g = grid ? static_cast<unsigned>(grid) : 1;
    if (type == LLAISYS_DTYPE_F32) {
        self_attention_f32_kernel<<<g, kBlock>>>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
    } else if (type == LLAISYS_DTYPE_BF16) {
        self_attention_bf16_kernel<<<g, kBlock>>>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
    } else {
        self_attention_f16_kernel<<<g, kBlock>>>(out, q, k, v, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
    }
    sync();
}

} // namespace llaisys::ops::ivcore
