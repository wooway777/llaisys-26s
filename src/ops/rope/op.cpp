#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>
#include <vector>

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    //TO_BE_IMPLEMENTED();
    // 任务-2.3: 实现旋转位置编码（RoPE）操作。
    // RoPE操作将输入张量in与位置ID张量pos_ids结合，
    // 并根据给定的旋转角度theta对输入张量进行旋转编码。旋转位置编码
    // 公式: out[i] = in[i] * cos(theta * pos_ids[i]) + in[i+1] * sin(theta * pos_ids[i])
    // 其中i表示输入张量的索引，pos_ids[i]表示对应的旋转位置ID，theta是旋转角度的缩放因子。
    CHECK_SAME_DEVICE(out, in, pos_ids);
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "rope: all tensors must be contiguous.");
    
    // 获取张量数据指针
    auto out_data = out->data();
    auto in_data = in->data();
    //auto weight_data = weight->data();
    auto pos_ids_data = pos_ids->data();

    // 获取维度信息
    auto in_shape = in->shape();
    auto out_shape = out->shape();
    auto pos_shape = pos_ids->shape();
    size_t seq_len = in_shape[0];
    size_t nhead = in_shape[1];
    size_t d = in_shape[2];
    size_t d_half = d / 2;
    auto dtype = in->dtype();
    CHECK_ARGUMENT(in_shape.size() == 3, "rope: in must be 3D");
    CHECK_ARGUMENT(out_shape == in_shape, "rope: out shape mismatch");
    CHECK_ARGUMENT(pos_shape.size() == 1 && pos_shape[0] == seq_len, "rope: pos_ids shape mismatch");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "rope: pos_ids must be int64");
    CHECK_ARGUMENT(out->dtype() == dtype, "rope: dtype mismatch");
    CHECK_ARGUMENT(d % 2 == 0, "rope: head dimension must be even");

    // 转换位置ID数据指针
    auto* pos_ids_ptr = reinterpret_cast<const int64_t*>(pos_ids_data);
    std::vector<float> cos_table(seq_len * d_half);
    std::vector<float> sin_table(seq_len * d_half);
    for (size_t s = 0; s < seq_len; ++s) {
        float pos = static_cast<float>(pos_ids_ptr[s]);
        for (size_t j = 0; j < d_half; ++j) {
            float exponent = static_cast<float>(2 * j) / static_cast<float>(d);
            float freq = std::pow(theta, exponent);
            float phi = pos / freq;
            cos_table[s * d_half + j] = std::cos(phi);
            sin_table[s * d_half + j] = std::sin(phi);
        }
    }

    // 根据数据类型进行处理
    switch (static_cast<llaisysDataType_t>(dtype)) {
        case LLAISYS_DTYPE_F32: {
            auto* in_ptr = reinterpret_cast<const float*>(in_data);
            auto* out_ptr = reinterpret_cast<float*>(out_data);

            for (size_t s = 0; s < seq_len; ++s) {
                for (size_t h = 0; h < nhead; ++h) {
                    const float* head_in = in_ptr + (s * nhead + h) * d;
                    float* head_out = out_ptr + (s * nhead + h) * d;

                    for (size_t j = 0; j < d_half; ++j) {
                        float cos_phi = cos_table[s * d_half + j];
                        float sin_phi = sin_table[s * d_half + j];

                        // 获取a_j 和 b_j
                        float a_j = head_in[j];
                        float b_j = head_in[d_half + j];

                        // 计算旋转后的值
                        head_out[j] = a_j * cos_phi - b_j * sin_phi;
                        head_out[d_half + j] = b_j * cos_phi + a_j * sin_phi;

                    }
                }
            }
            break;
        }
        case LLAISYS_DTYPE_F16: {
            auto* in_ptr = reinterpret_cast<const llaisys::fp16_t*>(in_data);
            auto* out_ptr = reinterpret_cast<llaisys::fp16_t*>(out_data);

            for (size_t s = 0; s < seq_len; ++s) {
                for (size_t h = 0; h < nhead; ++h) {
                    const llaisys::fp16_t* head_in = in_ptr + (s * nhead + h) * d;
                    llaisys::fp16_t* head_out = out_ptr + (s * nhead + h) * d;

                    for (size_t j = 0; j < d_half; ++j) {
                        float cos_phi = cos_table[s * d_half + j];
                        float sin_phi = sin_table[s * d_half + j];

                        // 获取a_j 和 b_j
                        float a_j = llaisys::utils::_f16_to_f32(head_in[j]);
                        float b_j = llaisys::utils::_f16_to_f32(head_in[d_half + j]);

                        // 计算旋转后的值
                        head_out[j] = llaisys::utils::_f32_to_f16(a_j * cos_phi - b_j * sin_phi);
                        head_out[d_half + j] = llaisys::utils::_f32_to_f16(b_j * cos_phi + a_j * sin_phi);

                    }
                }
            }
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            auto* in_ptr = reinterpret_cast<const llaisys::bf16_t*>(in_data);
            auto* out_ptr = reinterpret_cast<llaisys::bf16_t*>(out_data); 
            for (size_t s = 0; s < seq_len; ++s) {
                for (size_t h = 0; h < nhead; ++h) {
                    const llaisys::bf16_t* head_in = in_ptr + (s * nhead + h) * d;
                    llaisys::bf16_t* head_out = out_ptr + (s * nhead + h) * d;

                    for (size_t j = 0; j < d_half; ++j) {
                        float cos_phi = cos_table[s * d_half + j];
                        float sin_phi = sin_table[s * d_half + j];

                        // 获取a_j 和 b_j
                        float a_j = llaisys::utils::_bf16_to_f32(head_in[j]);
                        float b_j = llaisys::utils::_bf16_to_f32(head_in[d_half + j]);

                        // 计算旋转后的值
                        head_out[j] = llaisys::utils::_f32_to_bf16(a_j * cos_phi - b_j * sin_phi);
                        head_out[d_half + j] = llaisys::utils::_f32_to_bf16(b_j * cos_phi + a_j * sin_phi);

                    }
                }
            }
            break;  
        }
        default:
            throw std::runtime_error("rope: Unsupported data type");
    }   

}
} // namespace llaisys::ops
