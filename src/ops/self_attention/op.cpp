#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>
#include <vector>

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    //TO_BE_IMPLEMENTED();
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous.");

    // 获取张量数据指针
    auto attn_val_data = attn_val->data();
    auto q_data = q->data();
    auto k_data = k->data();
    auto v_data = v->data();

    // 获取维度信息
    auto q_shape = q->shape();
    auto k_shape = k->shape();
    auto v_shape = v->shape();
    auto out_shape = attn_val->shape();

    const int64_t seqlen = (int64_t)q_shape[0];
    const int64_t nhead = (int64_t)q_shape[1];
    const int64_t d = (int64_t)q_shape[2];
    const int64_t total_len = (int64_t)k_shape[0];
    const int64_t nkvhead = (int64_t)k_shape[1];
    const int64_t dv = (int64_t)v_shape[2];

    CHECK_ARGUMENT(q_shape.size() == 3, "self_attention: q must be 3D");
    CHECK_ARGUMENT(k_shape.size() == 3, "self_attention: k must be 3D");
    CHECK_ARGUMENT(v_shape.size() == 3, "self_attention: v must be 3D");
    CHECK_ARGUMENT(out_shape.size() == 3, "self_attention: out must be 3D");
    CHECK_ARGUMENT(k_shape[2] == q_shape[2], "self_attention: q and k head_dim mismatch");
    CHECK_ARGUMENT(v_shape[0] == k_shape[0] && v_shape[1] == k_shape[1], "self_attention: k and v shape mismatch");
    CHECK_ARGUMENT(out_shape[0] == q_shape[0] && out_shape[1] == q_shape[1] && out_shape[2] == v_shape[2],
                   "self_attention: output shape mismatch");
    CHECK_ARGUMENT(nkvhead > 0 && nhead % nkvhead == 0, "self_attention: invalid head grouping");
    // Must match torch:
    // key/value = repeat_interleave(head_group) along head dim => kv_head_idx = h / head_group
    // Causal mask uses tril(diagonal=S-L) => allow tk <= sq + (S-L)
    const int64_t diag = total_len - seqlen;

    // repeat_interleave(head_group) 的语义：kv_idx = h / head_group
    const int64_t head_group = nhead / nkvhead;

    auto dtype = q->dtype();

    // 根据数据类型进行处理
    switch (static_cast<llaisysDataType_t>(dtype)) {
    case LLAISYS_DTYPE_F32: {
        auto* q_ptr = reinterpret_cast<const float*>(q_data);
        auto* k_ptr = reinterpret_cast<const float*>(k_data);
        auto* v_ptr = reinterpret_cast<const float*>(v_data);
        auto* out = reinterpret_cast<float*>(attn_val_data);

        for (int64_t sq = 0; sq < seqlen; ++sq) {
            int64_t max_k = sq + diag;
            int64_t valid_len_i64 = max_k + 1;
            if (valid_len_i64 < 0) valid_len_i64 = 0;
            if (valid_len_i64 > total_len) valid_len_i64 = total_len;
            const int64_t valid_len = valid_len_i64;

            for (int64_t h = 0; h < nhead; ++h) {
                const int64_t kv_head_idx = (head_group > 0) ? (h / head_group) : 0;
                const float* q_head = q_ptr + (sq * nhead + h) * d;
                float* out_head = out + (sq * nhead + h) * dv;

                for (int64_t i = 0; i < dv; ++i) out_head[i] = 0.0f;
                if (valid_len == 0) continue;

                std::vector<float> scores((size_t)valid_len);
                float max_score = -INFINITY;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const float* k_head = k_ptr + (tk * nkvhead + kv_head_idx) * d;

                    float dot = 0.0f;
                    for (int64_t i = 0; i < d; ++i) dot += q_head[i] * k_head[i];

                    float s = dot * scale;
                    scores[(size_t)tk] = s;
                    if (s > max_score) max_score = s;
                }

                float exp_sum = 0.0f;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    float e = std::exp(scores[(size_t)tk] - max_score);
                    scores[(size_t)tk] = e;
                    exp_sum += e;
                }

                const float inv_sum = 1.0f / exp_sum;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const float w = scores[(size_t)tk] * inv_sum;
                    const float* v_head = v_ptr + (tk * nkvhead + kv_head_idx) * dv;
                    for (int64_t i = 0; i < dv; ++i) out_head[i] += w * v_head[i];
                }
            }
        }
        break;
    }

    case LLAISYS_DTYPE_F16: {
        auto* q_ptr = reinterpret_cast<const llaisys::fp16_t*>(q_data);
        auto* k_ptr = reinterpret_cast<const llaisys::fp16_t*>(k_data);
        auto* v_ptr = reinterpret_cast<const llaisys::fp16_t*>(v_data);
        auto* out = reinterpret_cast<llaisys::fp16_t*>(attn_val_data);

        for (int64_t sq = 0; sq < seqlen; ++sq) {
            int64_t max_k = sq + diag;
            int64_t valid_len_i64 = max_k + 1;
            if (valid_len_i64 < 0) valid_len_i64 = 0;
            if (valid_len_i64 > total_len) valid_len_i64 = total_len;
            const int64_t valid_len = valid_len_i64;

            for (int64_t h = 0; h < nhead; ++h) {
                const int64_t kv_head_idx = (head_group > 0) ? (h / head_group) : 0;
                const llaisys::fp16_t* q_head = q_ptr + (sq * nhead + h) * d;
                llaisys::fp16_t* out_head = out + (sq * nhead + h) * dv;

                std::vector<float> acc((size_t)dv, 0.0f);

                if (valid_len == 0) {
                    for (int64_t i = 0; i < dv; ++i) out_head[i] = llaisys::utils::_f32_to_f16(0.0f);
                    continue;
                }

                std::vector<float> scores((size_t)valid_len);
                float max_score = -INFINITY;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const llaisys::fp16_t* k_head = k_ptr + (tk * nkvhead + kv_head_idx) * d;

                    float dot = 0.0f;
                    for (int64_t i = 0; i < d; ++i) {
                        float qv = llaisys::utils::_f16_to_f32(q_head[i]);
                        float kv = llaisys::utils::_f16_to_f32(k_head[i]);
                        dot += qv * kv;
                    }

                    float s = dot * scale;
                    scores[(size_t)tk] = s;
                    if (s > max_score) max_score = s;
                }

                float exp_sum = 0.0f;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    float e = std::exp(scores[(size_t)tk] - max_score);
                    scores[(size_t)tk] = e;
                    exp_sum += e;
                }

                const float inv_sum = 1.0f / exp_sum;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const float w = scores[(size_t)tk] * inv_sum;
                    const llaisys::fp16_t* v_head = v_ptr + (tk * nkvhead + kv_head_idx) * dv;
                    for (int64_t i = 0; i < dv; ++i) {
                        float vv = llaisys::utils::_f16_to_f32(v_head[i]);
                        acc[(size_t)i] += w * vv;
                    }
                }

                for (int64_t i = 0; i < dv; ++i) out_head[i] = llaisys::utils::_f32_to_f16(acc[(size_t)i]);
            }
        }
        break;
    }

    case LLAISYS_DTYPE_BF16: {
        auto* q_ptr = reinterpret_cast<const llaisys::bf16_t*>(q_data);
        auto* k_ptr = reinterpret_cast<const llaisys::bf16_t*>(k_data);
        auto* v_ptr = reinterpret_cast<const llaisys::bf16_t*>(v_data);
        auto* out = reinterpret_cast<llaisys::bf16_t*>(attn_val_data);

        for (int64_t sq = 0; sq < seqlen; ++sq) {
            int64_t max_k = sq + diag;
            int64_t valid_len_i64 = max_k + 1;
            if (valid_len_i64 < 0) valid_len_i64 = 0;
            if (valid_len_i64 > total_len) valid_len_i64 = total_len;
            const int64_t valid_len = valid_len_i64;

            for (int64_t h = 0; h < nhead; ++h) {
                const int64_t kv_head_idx = (head_group > 0) ? (h / head_group) : 0;
                const llaisys::bf16_t* q_head = q_ptr + (sq * nhead + h) * d;
                llaisys::bf16_t* out_head = out + (sq * nhead + h) * dv;

                std::vector<float> acc((size_t)dv, 0.0f);

                if (valid_len == 0) {
                    for (int64_t i = 0; i < dv; ++i) out_head[i] = llaisys::utils::_f32_to_bf16(0.0f);
                    continue;
                }

                std::vector<float> scores((size_t)valid_len);
                float max_score = -INFINITY;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const llaisys::bf16_t* k_head = k_ptr + (tk * nkvhead + kv_head_idx) * d;

                    float dot = 0.0f;
                    for (int64_t i = 0; i < d; ++i) {
                        float qv = llaisys::utils::_bf16_to_f32(q_head[i]);
                        float kv = llaisys::utils::_bf16_to_f32(k_head[i]);
                        dot += qv * kv;
                    }

                    float s = dot * scale;
                    scores[(size_t)tk] = s;
                    if (s > max_score) max_score = s;
                }

                float exp_sum = 0.0f;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    float e = std::exp(scores[(size_t)tk] - max_score);
                    scores[(size_t)tk] = e;
                    exp_sum += e;
                }

                const float inv_sum = 1.0f / exp_sum;
                for (int64_t tk = 0; tk < valid_len; ++tk) {
                    const float w = scores[(size_t)tk] * inv_sum;
                    const llaisys::bf16_t* v_head = v_ptr + (tk * nkvhead + kv_head_idx) * dv;
                    for (int64_t i = 0; i < dv; ++i) {
                        float vv = llaisys::utils::_bf16_to_f32(v_head[i]);
                        acc[(size_t)i] += w * vv;
                    }
                }

                for (int64_t i = 0; i < dv; ++i) out_head[i] = llaisys::utils::_f32_to_bf16(acc[(size_t)i]);
            }
        }
        break;
    }

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(static_cast<llaisysDataType_t>(dtype));
    }
}
} // namespace llaisys::ops
