#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {
//After type dispatch, no longer requires the dtype parameter.
template <typename T>
void self_attention_(T *attn_val,
          const T *q,
          const T *k,
          const T *v,
          float scale,
          size_t qlen,
          size_t kvlen,//q和kv的len不一定相同
          size_t n_head,
          size_t n_kv_head,
          size_t qk_head_dim,
          size_t v_head_dim){
    const size_t members = n_head / n_kv_head;
    const size_t causal_offset = kvlen - qlen;//旧的kv都可见

    for(size_t query = 0; query < n_head; query++){
        // 计算注意力分数方阵,一个query对应一个
        std::vector<float> attention(qlen * kvlen, 0.0f);
        for(size_t q_pos = 0; q_pos < qlen; q_pos++){//利用_pos命名更直观
            const size_t visible_kv = causal_offset + q_pos + 1;
            float row_max = -INFINITY;

            for(size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {
                float score = 0.0f;
                for (size_t feature = 0; feature < qk_head_dim; feature++) {
                    const float q_value = llaisys::utils::cast<float>(
                        q[q_pos * n_head * qk_head_dim + query * qk_head_dim + feature]);
                    const float k_value = llaisys::utils::cast<float>(
                        k[kv_pos * n_kv_head * qk_head_dim + query/members * qk_head_dim + feature]);
                    score += q_value * k_value;
                }
                score *= scale;
                attention[q_pos * kvlen + kv_pos] = score;
                if (score > row_max) {
                    row_max = score;
                }
            }

            // 正确 Softmax（先逐个取e，再求和）
            // softmax(x_i) = exp(x_i) / [exp(x_1) + exp(x_2) + ... + exp(x_n)]
            // 错误写法（先求和再整体取e）
            // exp(x_1 + x_2 + ... + x_n)
            // 在q_pos循环内即可进行计算，因为是按行计算
            float row_sum = 0.0f;
            for (size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {//下三角掩码
                const size_t index = q_pos * kvlen + kv_pos;
                attention[index] = std::exp(attention[index] - row_max);//减去最大值维持数值稳定
                row_sum += attention[index];
            }
            for (size_t kv_pos = 0; kv_pos < visible_kv; kv_pos++) {
                attention[q_pos * kvlen + kv_pos] /= row_sum;
            }
        }

        for(size_t q_pos = 0; q_pos < qlen; q_pos++) {
            for(size_t feature = 0; feature < v_head_dim; feature++) {
                float sum = 0.0f;
                for (size_t kv_pos = 0; kv_pos < kvlen; kv_pos++) {
                    const float a_value = llaisys::utils::cast<float>(
                        attention[q_pos * kvlen +  kv_pos]);
                    //No transposition is required here.
                    const float v_value = llaisys::utils::cast<float>(
                        v[kv_pos * n_kv_head * v_head_dim + query/members * v_head_dim + feature]);
                    sum += a_value * v_value;
                }
                attn_val[q_pos * n_head * v_head_dim + query * v_head_dim + feature] =
                    llaisys::utils::cast<T>(sum);
            }
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val,
          const std::byte *q,
          const std::byte *k,
          const std::byte *v,
          llaisysDataType_t dtype,
          float scale,
          size_t qlen,
          size_t kvlen,
          size_t n_head,
          size_t n_kv_head,
          size_t qk_head_dim,
          size_t v_head_dim){
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val),
                     reinterpret_cast<const float *>(q),
                     reinterpret_cast<const float *>(k),
                     reinterpret_cast<const float *>(v),

                     scale, qlen, kvlen, n_head, n_kv_head, qk_head_dim, v_head_dim);
    case LLAISYS_DTYPE_F16:
        return self_attention_(
                     reinterpret_cast<llaisys::fp16_t *>(attn_val),
                     reinterpret_cast<const llaisys::fp16_t *>(q),
                     reinterpret_cast<const llaisys::fp16_t *>(k),
                     reinterpret_cast<const llaisys::fp16_t *>(v),
                     scale, qlen, kvlen, n_head, n_kv_head, qk_head_dim, v_head_dim);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(
                     reinterpret_cast<llaisys::bf16_t *>(attn_val),
                     reinterpret_cast<const llaisys::bf16_t *>(q),
                     reinterpret_cast<const llaisys::bf16_t *>(k),
                     reinterpret_cast<const llaisys::bf16_t *>(v),
                     scale, qlen, kvlen, n_head, n_kv_head, qk_head_dim, v_head_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu