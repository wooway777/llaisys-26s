#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    //TO_BE_IMPLEMENTED();
    // 任务-2.2: 实现RMS归一化操作。
    // RMS归一化公式: out = in / sqrt(mean(in^2) + eps) * weight
    // 其中mean(in^2)是输入张量in的平方的均值，eps是一个小的常数，用于防止除以零，
    // weight是一个可学习的缩放参数，通常与输入张量in的最后一个维度的大小相同。 
    CHECK_SAME_DEVICE(out, in, weight);
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "rms_norm: all tensors must be contiguous.");

    // 获取张量数据指针
    auto out_data = out->data();
    auto in_data = in->data();
    auto weight_data = weight->data();

    // 获取维度信息
    auto in_shape = in->shape();
    auto out_shape = out->shape();
    auto weight_shape = weight->shape();
    size_t batch_size = in_shape[0];
    size_t feature_size = in_shape[1];
    auto dtype = in->dtype();
    CHECK_ARGUMENT(in_shape.size() == 2, "rms_norm: in must be 2D");
    CHECK_ARGUMENT(out_shape.size() == 2, "rms_norm: out must be 2D");
    CHECK_ARGUMENT(weight_shape.size() == 1, "rms_norm: weight must be 1D");
    CHECK_ARGUMENT(out_shape == in_shape, "rms_norm: out shape mismatch");
    CHECK_ARGUMENT(weight_shape[0] == feature_size, "rms_norm: weight shape mismatch");
    CHECK_ARGUMENT(out->dtype() == dtype && weight->dtype() == dtype, "rms_norm: dtype mismatch");

    // 根据数据类型进行处理
    switch (static_cast<llaisysDataType_t>(dtype)) {
        case LLAISYS_DTYPE_F32: {
            auto* in_ptr = reinterpret_cast<const float*>(in_data);
            auto* weight_ptr = reinterpret_cast<const float*>(weight_data);
            auto* out_ptr = reinterpret_cast<float*>(out_data);

            for (size_t i = 0; i < batch_size; ++i){
                const float* row_in = in_ptr + i * feature_size;
                float* row_out = out_ptr + i * feature_size;

                // 计算平方和
                float sum_sq = 0.0f;
                for (size_t j = 0; j < feature_size; ++j){
                    sum_sq += row_in[j] * row_in[j];
                }

                // 计算RMS归一化因子
                float rms = std::sqrt(sum_sq / static_cast<float>(feature_size) + eps);
                float scale = 1.0f / rms;

                // 应用RMS归一化和权重
                for (size_t j = 0; j < feature_size; ++j) {
                    row_out[j] = weight_ptr[j] * row_in[j] * scale;
                }
            }
            break;
        }
        case LLAISYS_DTYPE_F16:{
            auto* in_ptr = reinterpret_cast<const llaisys::fp16_t*>(in_data);
            auto* weight_ptr = reinterpret_cast<const llaisys::fp16_t*>(weight_data);
            auto* out_ptr = reinterpret_cast<llaisys::fp16_t*>(out_data);

            for (size_t i = 0; i < batch_size; ++i){
                const llaisys::fp16_t* row_in = in_ptr + i * feature_size;
                llaisys::fp16_t* row_out = out_ptr + i * feature_size;

                // 计算平方和
                float sum_sq = 0.0f;
                for (size_t j = 0; j < feature_size; ++j){
                    float val = llaisys::utils::_f16_to_f32(row_in[j]);
                    sum_sq += val * val;
                }

                // 计算RMS归一化因子
                float rms = std::sqrt(sum_sq / static_cast<float>(feature_size) + eps);
                float scale = 1.0f / rms;

                // 应用RMS归一化和权重
                for (size_t j = 0; j < feature_size; ++j) {
                    float val_in = llaisys::utils::_f16_to_f32(row_in[j]);
                    float val_weight = llaisys::utils::_f16_to_f32(weight_ptr[j]);
                    row_out[j] = llaisys::utils::_f32_to_f16(val_weight * val_in * scale);
                }
            }
            break;
        }
        case LLAISYS_DTYPE_BF16:{
            auto* in_ptr = reinterpret_cast<const llaisys::bf16_t*>(in_data);
            auto* weight_ptr = reinterpret_cast<const llaisys::bf16_t*>(weight_data);
            auto* out_ptr = reinterpret_cast<llaisys::bf16_t*>(out_data);

            for (size_t i = 0; i < batch_size; ++i){
                const llaisys::bf16_t* row_in = in_ptr + i * feature_size;
                llaisys::bf16_t* row_out = out_ptr + i * feature_size;

                // 计算平方和
                float sum_sq = 0.0f;
                for (size_t j = 0; j < feature_size; ++j){
                    float val = llaisys::utils::_bf16_to_f32(row_in[j]);
                    sum_sq += val * val;
                }

                // 计算RMS归一化因子
                float rms = std::sqrt(sum_sq / static_cast<float>(feature_size) + eps);
                float scale = 1.0f / rms;

                // 应用RMS归一化和权重
                for (size_t j = 0; j < feature_size; ++j) {
                    float val_in = llaisys::utils::_bf16_to_f32(row_in[j]);
                    float val_weight = llaisys::utils::_bf16_to_f32(weight_ptr[j]);
                    row_out[j] = llaisys::utils::_f32_to_bf16(val_weight * val_in * scale);
                }
            }
            break;
        }
        default:
            throw std::runtime_error("rms_norm: Unsupported data type");    
    }
}
} // namespace llaisys::ops
