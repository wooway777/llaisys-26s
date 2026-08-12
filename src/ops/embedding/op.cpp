#include "op.hpp"

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    //TO_BE_IMPLEMENTED();
    //从weight（2-D）中复制index（1-D）中的行到output（2-D）。index必须是Int64类型（PyTorch中int的默认数据类型）。
    CHECK_SAME_DEVICE(out, index, weight);
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "embedding: all tensors must be contiguous.");
    CHECK_ARGUMENT(index->shape().size() == 1, "embedding: index must be 1D");
    CHECK_ARGUMENT(weight->shape().size() == 2, "embedding: weight must be 2D");
    CHECK_ARGUMENT(out->shape().size() == 2, "embedding: out must be 2D");
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64, "embedding: index must be int64");
    CHECK_ARGUMENT(out->dtype() == weight->dtype(), "embedding: out and weight dtype mismatch");
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0] && out->shape()[1] == weight->shape()[1],
                   "embedding: output shape mismatch");

    // 获取张量数据指针
    auto out_data = out->data();
    auto index_data = index->data();
    auto weight_data = weight->data();

    // 获取维度信息 
    auto out_shape = out->shape();
    auto index_shape = index->shape();
    auto weight_shape = weight->shape();
    
    size_t num_indices = index_shape[0];
    size_t embedding_dim = weight_shape[1];
    auto dtype = weight->dtype();

    // 转换索引数据指针
    auto* index_ptr = reinterpret_cast<const int64_t*>(index_data);

    // 根据数据类型进行处理
    switch (static_cast<llaisysDataType_t>(dtype)) {
    case LLAISYS_DTYPE_F32: {
        auto* weight_ptr = reinterpret_cast<const float*>(weight_data);
        auto* out_ptr = reinterpret_cast<float*>(out_data);
        
        for (size_t i = 0; i < num_indices; i++) {
            int64_t idx = index_ptr[i];
            CHECK_ARGUMENT(idx >= 0 && idx < static_cast<int64_t>(weight_shape[0]), "embedding: index out of range");
            const float* src_row = weight_ptr + idx * embedding_dim;
            float* dst_row = out_ptr + i * embedding_dim;
            
            for (size_t j = 0; j < embedding_dim; j++) {
                dst_row[j] = src_row[j];
            }
        }
        break;
    }
    
    case LLAISYS_DTYPE_F16: {
        auto* weight_ptr = reinterpret_cast<const llaisys::fp16_t*>(weight_data);
        auto* out_ptr = reinterpret_cast<llaisys::fp16_t*>(out_data);
        
        for (size_t i = 0; i < num_indices; i++) {
            int64_t idx = index_ptr[i];
            CHECK_ARGUMENT(idx >= 0 && idx < static_cast<int64_t>(weight_shape[0]), "embedding: index out of range");
            const llaisys::fp16_t* src_row = weight_ptr + idx * embedding_dim;
            llaisys::fp16_t* dst_row = out_ptr + i * embedding_dim;
            
            for (size_t j = 0; j < embedding_dim; j++) {
                dst_row[j] = src_row[j];
            }
        }
        break;
    }
    
    case LLAISYS_DTYPE_BF16: {
        auto* weight_ptr = reinterpret_cast<const llaisys::bf16_t*>(weight_data);
        auto* out_ptr = reinterpret_cast<llaisys::bf16_t*>(out_data);
        
        for (size_t i = 0; i < num_indices; i++) {
            int64_t idx = index_ptr[i];
            CHECK_ARGUMENT(idx >= 0 && idx < static_cast<int64_t>(weight_shape[0]), "embedding: index out of range");
            const llaisys::bf16_t* src_row = weight_ptr + idx * embedding_dim;
            llaisys::bf16_t* dst_row = out_ptr + i * embedding_dim;
            
            for (size_t j = 0; j < embedding_dim; j++) {
                dst_row[j] = src_row[j];
            }
        }
        break;
    }
    
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(static_cast<llaisysDataType_t>(dtype));
    }

    }

} // namespace llaisys::ops
