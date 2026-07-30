#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"
#include <vector>
#include <limits>
#include <algorithm>
#include <cmath>

template <typename T>
void self_attention_(T *attn_val,
                    const T *q,
                    const T *k,
                    const T *v,
                    size_t qlen,
                    size_t kvlen,
                    size_t nhead,
                    size_t nkvhead,
                    size_t head_dim,
                    size_t value_dim,
                    float scale) {
        std::vector<float> temp(qlen * nhead * kvlen);
        for(size_t i = 0; i < qlen; i++) {
        for(size_t j = 0; j < nhead; j++) {
            for(size_t k_idx = 0; k_idx < kvlen; k_idx++) {
                float dot_product = 0.0f;
                for(size_t d = 0; d < head_dim; d++) {
                    float q_val = llaisys::utils::cast<float>
                        (q[i * nhead * head_dim + j * head_dim + d]);

                    float k_val = llaisys::utils::cast<float>
                        (k[k_idx * nkvhead * head_dim + j / (nhead / nkvhead) * head_dim + d]);
                    dot_product += q_val * k_val;
                }
                dot_product *= scale;
                temp[i * nhead * kvlen + j * kvlen + k_idx] = dot_product;
            }
        }
    }
    size_t prefix = kvlen - qlen;
    for(size_t i = 0; i < qlen; i++) {
        for(size_t j = 0; j < nhead; j++) {
            float sum_exp = 0.0f;
            float max_val = -std::numeric_limits<float>::infinity();

            //decoder阶段每次进行推理的token数量很少，使用kvcache并且进行掩码处理时
            //不仅要对当前推理的可见token进行softmax计算，还要对之前的token进行softmax计算
            //kvlen是整个序列的长度（包括prefill阶段推理得到的token和decoder阶段已经推理得到的token）
            //所以在掩码处理时不能简单的idx<i，而是要考虑到之前prefil和decode的token数量
            //即总长度-当前q的token长度,加上i表示当前token的索引，+1表示也可以看到自己本身
            for(size_t k_idx = 0; k_idx < prefix + i + 1; k_idx++) {
                max_val = std::max(max_val, temp[i * nhead * kvlen + j * kvlen + k_idx]);
            }
            for(size_t k_idx = 0; k_idx < kvlen; k_idx++) {
                if(k_idx >= prefix + i + 1) {
                    temp[i * nhead * kvlen + j * kvlen + k_idx] = 
                   0.0f;
                }
                else
                {
                    temp[i * nhead * kvlen + j * kvlen + k_idx] = 
                    std::exp((temp[i * nhead * kvlen + j * kvlen + k_idx]) - max_val);
                    sum_exp +=(temp[i * nhead * kvlen + j * kvlen + k_idx]);
                }
            }
            for(size_t k_idx = 0; k_idx < prefix + i + 1; k_idx++) {
                temp[i * nhead * kvlen + j * kvlen + k_idx] /= sum_exp;
            }
        }
        
    }
    //Temp形状：seq_len, nhead, kvlen
    //v形状:kvlen, nkvhead, value_dim
    for(size_t i = 0; i < qlen; i++) {
        for(size_t j = 0; j < nhead; j++) {
            for(size_t d = 0; d < value_dim; d++) {
                float weighted_sum = 0.0f;
                for(size_t k_idx = 0; k_idx < kvlen; k_idx++) {
                    float attn_weight = temp[i * nhead * kvlen + j * kvlen + k_idx];

                    float v_val = llaisys::utils::cast<float>
                    (v[k_idx * nkvhead * value_dim + j / (nhead / nkvhead) * value_dim + d]);
                    weighted_sum += attn_weight * v_val;
                }
                attn_val[i * nhead * value_dim + j * value_dim + d] = 
                llaisys::utils::cast<T>(weighted_sum);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    llaisysDataType_t type,
                    size_t qlen,
                    size_t kvlen,
                    size_t nhead,
                    size_t nkvhead,
                    size_t head_dim,
                    size_t value_dim,
                    float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val),
                               reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k),
                               reinterpret_cast<const float *>(v),
                               qlen,
                               kvlen,
                               nhead,
                               nkvhead,
                               head_dim,
                               value_dim,
                               scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val),
                               reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k),
                               reinterpret_cast<const llaisys::bf16_t *>(v),
                               qlen,
                               kvlen,
                               nhead,
                               nkvhead,
                               head_dim,
                               value_dim,
                               scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val),
                               reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k),
                               reinterpret_cast<const llaisys::fp16_t *>(v),
                               qlen,
                               kvlen,
                               nhead,
                               nkvhead,
                               head_dim,
                               value_dim,
                               scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
