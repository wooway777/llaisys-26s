#include "self_attention_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace llaisys::ops::iluvatar {

// One thread per (query, head) pair. Bit-exact mirror of the CPU kernel:
//   * sequential fp32 dot product (no FMA contraction)
//   * dot *= scale, causal break at j > last
//   * numerically-stable softmax with exp via the double-precision wrapper
//     (bit-identical to glibc expf), 1.f/sum_exp (IEEE division)
//   * weighted sum of values, acc * inv_sum, cast to output dtype
// The scores[] scratch buffer is allocated by the launcher (kvlen floats per
// (i,h) thread) rather than a fixed local array.
template <typename T>
__global__ void self_attention_kernel(T *out, const T *q, const T *k, const T *v,
                                      float *scores, float scale,
                                      size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                                      size_t dk, size_t dv) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh;
    if (idx >= total) {
        return;
    }
    size_t i = idx / nh;
    size_t h = idx % nh;
    size_t group = nh / nkvh;
    size_t hk = h / group;

    const T *qh = q + (i * nh + h) * dk;
    const T *kh_base = k + hk * dk;          // k[j, hk, :]
    const T *vh_base = v + hk * dv;          // v[j, hk, :]
    T *oh = out + (i * nh + h) * dv;
    float *sc = scores + idx * kvlen;

    // 1. Scaled scores for valid (unmasked) keys.
    ptrdiff_t last = static_cast<ptrdiff_t>(i) + static_cast<ptrdiff_t>(kvlen - qlen);
    float max_score = -INFINITY;
    size_t valid = 0;
    for (size_t j = 0; j < kvlen; j++) {
        if (static_cast<ptrdiff_t>(j) > last) {
            break; // remaining keys are masked (causal)
        }
        const T *kj = kh_base + j * nkvh * dk;
        float dot = 0.f;
        for (size_t c = 0; c < dk; c++) {
            dot += to_f32(qh[c]) * to_f32(kj[c]);
        }
        dot *= scale;
        sc[valid++] = dot;
        if (dot > max_score) {
            max_score = dot;
        }
    }

    // 2. Softmax (numerically stable).
    float sum_exp = 0.f;
    for (size_t t = 0; t < valid; t++) {
        float e = expf_host(sc[t] - max_score);
        sc[t] = e;
        sum_exp += e;
    }
    float inv_sum = (sum_exp > 0.f) ? 1.f / sum_exp : 0.f;

    // 3. Weighted sum of values.
    for (size_t c = 0; c < dv; c++) {
        float acc = 0.f;
        for (size_t t = 0; t < valid; t++) {
            const T *vj = vh_base + t * nkvh * dv;
            acc += sc[t] * to_f32(vj[c]);
        }
        oh[c] = from_f32<T>(acc * inv_sum);
    }
}

void self_attention(std::byte *out, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t type, float scale,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                    size_t dk, size_t dv) {
    size_t total = qlen * nh;
    if (total == 0) {
        return;
    }
    float *d_scores = nullptr;
    CHECK_ILUVATAR(cudaMalloc(&d_scores, total * kvlen * sizeof(float)));

    const int threads = 64;
    const int blocks = (total + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                                   reinterpret_cast<const float *>(q),
                                                   reinterpret_cast<const float *>(k),
                                                   reinterpret_cast<const float *>(v),
                                                   d_scores, scale, qlen, kvlen, nh, nkvh, dk, dv);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                                   reinterpret_cast<const llaisys::bf16_t *>(q),
                                                   reinterpret_cast<const llaisys::bf16_t *>(k),
                                                   reinterpret_cast<const llaisys::bf16_t *>(v),
                                                   d_scores, scale, qlen, kvlen, nh, nkvh, dk, dv);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                                   reinterpret_cast<const llaisys::fp16_t *>(q),
                                                   reinterpret_cast<const llaisys::fp16_t *>(k),
                                                   reinterpret_cast<const llaisys::fp16_t *>(v),
                                                   d_scores, scale, qlen, kvlen, nh, nkvh, dk, dv);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));

    CHECK_ILUVATAR(cudaFree(d_scores));
}

} // namespace llaisys::ops::iluvatar
