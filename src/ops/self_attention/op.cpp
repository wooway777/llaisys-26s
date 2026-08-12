#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    CHECK_ARGUMENT(attn_val->ndim() == 3, "SelfAttention output must be a 3D tensor");
    CHECK_ARGUMENT(q->ndim() == 3, "SelfAttention query must be a 3D tensor");
    CHECK_ARGUMENT(k->ndim() == 3, "SelfAttention key must be a 3D tensor");
    CHECK_ARGUMENT(v->ndim() == 3, "SelfAttention value must be a 3D tensor");

    const size_t query_length = q->shape()[0];
    const size_t query_head_count = q->shape()[1];
    const size_t key_dimension = q->shape()[2];
    const size_t kv_length = k->shape()[0];
    const size_t kv_head_count = k->shape()[1];
    const size_t value_dimension = v->shape()[2];

    CHECK_ARGUMENT(query_length > 0, "SelfAttention query length must be greater than zero");
    CHECK_ARGUMENT(kv_length >= query_length, "SelfAttention KV length must not be shorter than query length");
    CHECK_ARGUMENT(query_head_count > 0, "SelfAttention query head count must be greater than zero");
    CHECK_ARGUMENT(kv_head_count > 0, "SelfAttention KV head count must be greater than zero");
    CHECK_ARGUMENT(key_dimension > 0, "SelfAttention key dimension must be greater than zero");
    CHECK_ARGUMENT(value_dimension > 0, "SelfAttention value dimension must be greater than zero");
    CHECK_ARGUMENT(k->shape()[2] == key_dimension, "SelfAttention query and key dimensions must match");
    CHECK_ARGUMENT(v->shape()[0] == kv_length, "SelfAttention key and value lengths must match");
    CHECK_ARGUMENT(v->shape()[1] == kv_head_count, "SelfAttention key and value head counts must match");
    CHECK_ARGUMENT(
        query_head_count % kv_head_count == 0,
        "SelfAttention query head count must be divisible by KV head count");
    CHECK_ARGUMENT(
        attn_val->shape()[0] == query_length
            && attn_val->shape()[1] == query_head_count
            && attn_val->shape()[2] == value_dimension,
        "SelfAttention output shape must be [query_length, query_heads, value_dimension]");
    CHECK_ARGUMENT(
        attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
        "SelfAttention tensors must be contiguous");

    core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            attn_val->dtype(),
            query_length,
            kv_length,
            query_head_count,
            kv_head_count,
            key_dimension,
            value_dimension,
            scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
