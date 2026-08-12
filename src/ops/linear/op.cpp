#include "op.hpp"

#include "../../utils.hpp"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    //TO_BE_IMPLEMENTED();
    // 任务-2.1: 实现线性变换操作。
    // 线性变换公式: out = in * weight^T + bias

    // 检查输入
    if (!out || !in || !weight) {
        throw std::runtime_error("linear: out, in, and weight tensors must not be null");
    }
    CHECK_SAME_DEVICE(out, in, weight);
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous()
               && (!bias || bias->isContiguous()),
           "linear: all tensors must be contiguous.");

    // 获取张量数据指针
    auto out_shape = out->shape();
    auto in_shape = in->shape();
    auto weight_shape = weight->shape();

    if (in_shape.size() != 2 || weight_shape.size() != 2) {
        throw std::runtime_error("linear: only supports 2D input and weight tensors");
    }

    const size_t batch_size = in_shape[0];
    const size_t in_features = in_shape[1];
    const size_t out_features = weight_shape[0];
    const size_t weight_in_features = weight_shape[1];

    if (weight_in_features != in_features) {
        throw std::runtime_error("linear: weight shape mismatch, expected weight_in_features to match in_features");
    }

    if (out_shape[0] != batch_size || out_shape[1] != out_features) {
        throw std::runtime_error("linear:out shape mismatch, expected out_shape == [batch, out_features]");
    }

    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        CHECK_SAME_DEVICE(out, bias);
        auto bias_shape = bias->shape();
        if (bias_shape.size() != 1 || bias_shape[0] != out_features) {
            throw std::runtime_error("linear: bias shape mismatch, expected bias.shape == (out_features,)");
        }
    }

    // dtype check
    auto dtype = in->dtype();
    if (weight->dtype() != dtype || out->dtype() != dtype) {
        throw std::runtime_error ("linear: dtype mismatch  amont in/weight/out");
    }
    if (has_bias && bias->dtype() != dtype) {
        throw std::runtime_error("linear: bias dtype mismatch");
    }

    // 获取数据指针
    auto in_data = in->data();
    auto weight_data = weight->data();
    auto out_data = out->data();
    const std::byte* bias_data = has_bias ? bias->data() : nullptr;

    // 根据数据类型进行处理
    switch (static_cast<llaisysDataType_t>(dtype)) {
        case LLAISYS_DTYPE_F32: {
            const float* x = reinterpret_cast<const float*>(in_data);
            const float* w = reinterpret_cast<const float*>(weight_data);
            float* y = reinterpret_cast<float*>(out_data);
            const float* b = has_bias ? reinterpret_cast<const float*>(bias_data) : nullptr;

            for (size_t n = 0; n < batch_size; ++n){
                const float* x_row = x + n * in_features;
                float* y_row = y + n * out_features;
                for (size_t o = 0; o < out_features; ++o){
                    float acc = has_bias ? b[o] : 0.0f;
                    const float* w_row = w + o * in_features;
                    for (size_t i = 0; i < in_features; ++i) {
                        acc += x_row[i] * w_row[i];
                    }
                    y_row[o] = acc;
                }
            }
            break;

        }

        case LLAISYS_DTYPE_F16: {
            const llaisys::fp16_t* x = reinterpret_cast<const llaisys::fp16_t*>(in_data);
            const llaisys::fp16_t* w = reinterpret_cast<const llaisys::fp16_t*>(weight_data);
            llaisys::fp16_t* y = reinterpret_cast<llaisys::fp16_t*>(out_data);
            const llaisys::fp16_t* b = has_bias ? reinterpret_cast<const llaisys::fp16_t*>(bias_data) : nullptr;

            for (size_t n = 0; n < batch_size; ++n){
                const llaisys::fp16_t* x_row = x + n * in_features;
                llaisys::fp16_t* y_row = y + n * out_features;
                for (size_t o = 0; o < out_features; ++o){
                    float acc = has_bias ? llaisys::utils::_f16_to_f32(b[o]) : 0.0f;
                    const llaisys::fp16_t* w_row = w + o * in_features;
                    for (size_t i = 0; i < in_features; ++i) {
                        acc += llaisys::utils::_f16_to_f32(x_row[i]) * llaisys::utils::_f16_to_f32(w_row[i]);
                    }
                    y_row[o] = llaisys::utils::_f32_to_f16(acc);
                }
            }
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            const llaisys::bf16_t* x = reinterpret_cast<const llaisys::bf16_t*>(in_data);
            const llaisys::bf16_t* w = reinterpret_cast<const llaisys::bf16_t*>(weight_data);
            llaisys::bf16_t* y = reinterpret_cast<llaisys::bf16_t*>(out_data);
            const llaisys::bf16_t* b = has_bias ? reinterpret_cast<const llaisys::bf16_t*>(bias_data) : nullptr;

            for (size_t n = 0; n < batch_size; ++n){
                const llaisys::bf16_t* x_row = x + n * in_features;
                llaisys::bf16_t* y_row = y + n * out_features;
                for (size_t o = 0; o < out_features; ++o){
                    float acc = has_bias ? llaisys::utils::_bf16_to_f32(b[o]) : 0.0f;
                    const llaisys::bf16_t* w_row = w + o * in_features;
                    for (size_t i = 0; i < in_features; ++i) {
                        acc += llaisys::utils::_bf16_to_f32(x_row[i]) * llaisys::utils::_bf16_to_f32(w_row[i]);
                    }
                    y_row[o] = llaisys::utils::_f32_to_bf16(acc);
                }
            }
            break;
        }
        default:
            throw std::runtime_error("linear: Unsupported data type");
    }
}
} // namespace llaisys::ops
