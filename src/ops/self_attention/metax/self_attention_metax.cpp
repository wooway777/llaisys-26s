#include "self_attention_metax.hpp"

#include "../../metax/common.hpp"

namespace llaisys::ops::metax {

__global__ void selfAttentionKernel(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t dtype,
    size_t qlen,
    size_t kvlen,
    size_t nh,
    size_t nkvh,
    size_t hd,
    float scale) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh * hd;
    if (i >= total) {
        return;
    }

    size_t d = i % hd;
    size_t tmp = i / hd;
    size_t h = tmp % nh;
    size_t qi = tmp / nh;

    size_t group = nh / nkvh;
    size_t kvh = h / group;
    size_t last_k = qi + (kvlen - qlen);

    float max_score = -3.402823466e+38F;
    for (size_t kj = 0; kj <= last_k; ++kj) {
        float score = 0.0f;
        for (size_t t = 0; t < hd; ++t) {
            float qv = maybeTf32(
                loadScalar(q, (qi * nh + h) * hd + t, dtype), dtype);
            float kv = maybeTf32(
                loadScalar(k, (kj * nkvh + kvh) * hd + t, dtype), dtype);
            score += qv * kv;
        }
        score *= scale;
        if (score > max_score) {
            max_score = score;
        }
    }

    float denom = 0.0f;
    for (size_t kj = 0; kj <= last_k; ++kj) {
        float score = 0.0f;
        for (size_t t = 0; t < hd; ++t) {
            float qv = maybeTf32(
                loadScalar(q, (qi * nh + h) * hd + t, dtype), dtype);
            float kv = maybeTf32(
                loadScalar(k, (kj * nkvh + kvh) * hd + t, dtype), dtype);
            score += qv * kv;
        }
        score *= scale;

        float weight = expf(score - max_score);
        denom += weight;
    }

    float out = 0.0f;
    for (size_t kj = 0; kj <= last_k; ++kj) {
        float score = 0.0f;
        for (size_t t = 0; t < hd; ++t) {
            float qv = maybeTf32(
                loadScalar(q, (qi * nh + h) * hd + t, dtype), dtype);
            float kv = maybeTf32(
                loadScalar(k, (kj * nkvh + kvh) * hd + t, dtype), dtype);
            score += qv * kv;
        }
        score *= scale;

        float prob = expf(score - max_score) / denom;
        out += maybeTf32(prob, dtype) * maybeTf32(
            loadScalar(v, (kj * nkvh + kvh) * hd + d, dtype), dtype);
    }

    storeScalar(attn_val, i, dtype, out);
}

void self_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t dtype,
    size_t qlen,
    size_t kvlen,
    size_t nh,
    size_t nkvh,
    size_t hd,
    float scale,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    size_t total = qlen * nh * hd;
    int threads = 256;
    selfAttentionKernel<<<blocksFor(total, threads), threads, 0, toMcStream(stream)>>>(
        attn_val, q, k, v, dtype, qlen, kvlen, nh, nkvh, hd, scale);
    LLAISYS_MC_CHECK(mcGetLastError());
    LLAISYS_MC_CHECK(mcStreamSynchronize(toMcStream(stream)));
}

} // namespace llaisys::ops::metax
