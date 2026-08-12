#include "self_attention_cpu.hpp"
#include "../../cpu_common.hpp"
#include <cmath>
#include <vector>

namespace llaisys::ops::cpu {
namespace {

// self_attention: softmax(q@k^T*scale + mask) @ v，含 GQA(rep=nh/nkvh) 与因果掩码。
// 因果掩码：q[i] 只能看 j <= i+(kvlen-qlen) 的 key（-inf → softmax 概率为 0）。
template <typename T>
void self_attention_(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                     size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {
    T *o = reinterpret_cast<T *>(attn_val);
    const T *qq = reinterpret_cast<const T *>(q);
    const T *kk = reinterpret_cast<const T *>(k);
    const T *vv = reinterpret_cast<const T *>(v);
    size_t rep = nh / nkvh;                        // GQA：每个 kv head 服务 rep 个 query head
    int64_t diag = (int64_t)kvlen - (int64_t)qlen;
    std::vector<float> scores(kvlen);

    for (size_t qh = 0; qh < nh; qh++) {
        size_t kvh = qh / rep;                     // 找到该 query head 对应的 kv head
        for (size_t i = 0; i < qlen; i++) {
            float max_s = -INFINITY;
            for (size_t j = 0; j < kvlen; j++) {
                if ((int64_t)j > (int64_t)i + diag) { scores[j] = -INFINITY; continue; }  // 掩码
                float acc = 0.0f;
                for (size_t d = 0; d < hd; d++) {
                    acc += toFloat(qq[(i * nh + qh) * hd + d]) * toFloat(kk[(j * nkvh + kvh) * hd + d]);
                }
                scores[j] = acc * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }
            float sum = 0.0f;
            for (size_t j = 0; j < kvlen; j++) {   // 数值稳定 softmax：先减 max 再 exp
                if (scores[j] == -INFINITY) continue;
                scores[j] = std::exp(scores[j] - max_s);
                sum += scores[j];
            }
            for (size_t d = 0; d < hd; d++) {      // 加权求和 V
                float acc = 0.0f;
                for (size_t j = 0; j < kvlen; j++) {
                    if (scores[j] == -INFINITY) continue;
                    acc += (scores[j] / sum) * toFloat(vv[(j * nkvh + kvh) * hd + d]);
                }
                o[(i * nh + qh) * hd + d] = fromFloat<T>(acc);
            }
        }
    }
}

} // namespace

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {
    CPU_DISPATCH(type, self_attention_, attn_val, q, k, v, qlen, kvlen, nh, nkvh, hd, scale);
}

} // namespace llaisys::ops::cpu
