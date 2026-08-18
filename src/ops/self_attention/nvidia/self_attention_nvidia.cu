#include "self_attention_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// ① 计算分数核：每个线程算一个 score[i][qh][j] = q·k*scale。
//    因果掩码：q 只能看 j <= i+diag 的 key（diag = kvlen - qlen），越界处写 -inf。
template <typename T>
__global__ void attn_scores_kernel(const T *q, const T *k, float *scores,
                                   size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh * kvlen;
    if (i >= total) return;
    size_t j = i % kvlen;                     // key 下标
    size_t rest = i / kvlen;                  // (qi, qh) 展平
    size_t qh = rest % nh;
    size_t qi = rest / nh;
    size_t rep = nh / nkvh;                   // GQA：每个 kv head 服务 rep 个 query head
    size_t kvh = qh / rep;                    // 该 query head 对应的 kv head
    int64_t diag = (int64_t)kvlen - (int64_t)qlen;
    if ((int64_t)j > (int64_t)qi + diag) { scores[i] = -INFINITY; return; }   // 掩码
    float acc = 0.0f;
    for (size_t d = 0; d < hd; d++) {
        acc += (float)q[(qi * nh + qh) * hd + d] * (float)k[(j * nkvh + kvh) * hd + d];
    }
    scores[i] = acc * scale;
}

// ② softmax + 加权求和核：每 (query i, head qh) 一个线程。
//    数值稳定 softmax：先减 max 再 exp，最后按概率加权求和 V（与 CPU 版逻辑一致）。
template <typename T>
__global__ void attn_softmax_kernel(const float *scores, const T *v, T *out,
                                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd) {
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;   // row = qi*nh + qh
    if (row >= qlen * nh) return;
    size_t qh = row % nh, qi = row / nh;
    size_t kvh = qh / (nh / nkvh);
    const float *sr = scores + row * kvlen;   // 该 (qi,qh) 的所有分数

    float mx = -INFINITY;
    for (size_t j = 0; j < kvlen; j++) if (sr[j] > mx) mx = sr[j];   // 找 max（数值稳定）
    float sum = 0.0f;
    for (size_t j = 0; j < kvlen; j++) if (sr[j] != -INFINITY) sum += expf(sr[j] - mx);

    for (size_t d = 0; d < hd; d++) {
        float acc = 0.0f;
        for (size_t j = 0; j < kvlen; j++) {
            if (sr[j] == -INFINITY) continue;
            acc += (expf(sr[j] - mx) / sum) * (float)v[(j * nkvh + kvh) * hd + d];
        }
        out[(qi * nh + qh) * hd + d] = (T)acc;
    }
}

template <typename T>
void self_attention_launch(const std::byte *q, const std::byte *k, const std::byte *v, std::byte *out,
                           size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale, cudaStream_t stream) {
    // 临时分数缓冲：所有 (qi,qh,j) 的 score，float 精度
    float *scores;
    CUDA_CHECK(cudaMalloc(&scores, qlen * nh * kvlen * sizeof(float)));
    int b1, t1;
    config(qlen * nh * kvlen, b1, t1);
    attn_scores_kernel<<<b1, t1, 0, stream>>>(reinterpret_cast<const T *>(q), reinterpret_cast<const T *>(k),
                                              scores, qlen, kvlen, nh, nkvh, hd, scale);
    int b2, t2;
    config(qlen * nh, b2, t2);
    attn_softmax_kernel<T><<<b2, t2, 0, stream>>>(scores, reinterpret_cast<const T *>(v),
                                                  reinterpret_cast<T *>(out), qlen, kvlen, nh, nkvh, hd);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(scores));
}

} // namespace

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, self_attention_launch, q, k, v, attn_val, qlen, kvlen, nh, nkvh, hd, scale, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia
