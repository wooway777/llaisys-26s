#include "self_attention_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cmath>

__global__ void self_attention_kernel(void *attn_val, const void *q, const void *k, const void *v, llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh;
    if (idx >= total) {
        return;
    }

    size_t qpos = idx / nh;
    size_t head = idx % nh;
    size_t kv_head = head / (nh / nkvh);
    size_t first_allowed = kvlen - qlen + qpos + 1;

    float max_score = -INFINITY;
    for (size_t kpos = 0; kpos < first_allowed; ++kpos) {
        float score = 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            float qv = llaisys::ops::moore::load_value(q, (qpos * nh + head) * hd + d, type);
            float kv = llaisys::ops::moore::load_value(k, (kpos * nkvh + kv_head) * hd + d, type);
            score += qv * kv;
        }
        score *= scale;
        if (score > max_score) {
            max_score = score;
        }
    }

    float denom = 0.0f;
    for (size_t kpos = 0; kpos < first_allowed; ++kpos) {
        float score = 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            float qv = llaisys::ops::moore::load_value(q, (qpos * nh + head) * hd + d, type);
            float kv = llaisys::ops::moore::load_value(k, (kpos * nkvh + kv_head) * hd + d, type);
            score += qv * kv;
        }
        denom += expf(score * scale - max_score);
    }

    for (size_t d = 0; d < hd; ++d) {
        float value = 0.0f;
        for (size_t kpos = 0; kpos < first_allowed; ++kpos) {
            float score = 0.0f;
            for (size_t inner = 0; inner < hd; ++inner) {
                float qv = llaisys::ops::moore::load_value(q, (qpos * nh + head) * hd + inner, type);
                float kv = llaisys::ops::moore::load_value(k, (kpos * nkvh + kv_head) * hd + inner, type);
                score += qv * kv;
            }
            float prob = expf(score * scale - max_score) / denom;
            float vv = llaisys::ops::moore::load_value(v, (kpos * nkvh + kv_head) * hd + d, type);
            value += prob * vv;
        }
        llaisys::ops::moore::store_value(attn_val, (qpos * nh + head) * hd + d, value, type);
    }
}

namespace llaisys::ops::moore {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 128;
        size_t total = qlen * nh;
        int grid = static_cast<int>((total + block - 1) / block);
        self_attention_kernel<<<grid, block>>>(attn_val, q, k, v, type, qlen, kvlen, nh, nkvh, hd, scale);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
