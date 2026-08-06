#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/self_attention_metax.hpp"
#endif


namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    ASSERT(attn_val->ndim() == 3, "SelfAttention: output must be 3D.");
    ASSERT(q->ndim() == 3, "SelfAttention: query must be 3D.");
    ASSERT(k->ndim() == 3, "SelfAttention: key must be 3D.");
    ASSERT(v->ndim() == 3, "SelfAttention: value must be 3D.");

    const size_t query_len = q->shape()[0];
    const size_t total_len = k->shape()[0];
    const size_t num_heads = q->shape()[1];
    const size_t num_kv_heads = k->shape()[1];
    const size_t head_dim = q->shape()[2];
    const size_t value_dim = v->shape()[2];

    ASSERT(query_len > 0 && total_len > 0, "SelfAttention: sequence lengths must be positive.");
    ASSERT(query_len <= total_len,
           "SelfAttention: query length must not exceed key/value length.");
    ASSERT(num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0,
           "SelfAttention: query heads must be divisible by key/value heads.");
    ASSERT(head_dim > 0 && value_dim > 0,
           "SelfAttention: head dimensions must be positive.");
    ASSERT(k->shape()[2] == head_dim,
           "SelfAttention: query and key head dimensions must match.");
    ASSERT(v->shape()[0] == total_len && v->shape()[1] == num_kv_heads,
           "SelfAttention: key and value shapes are incompatible.");
    ASSERT(attn_val->shape()[0] == query_len
               && attn_val->shape()[1] == num_heads
               && attn_val->shape()[2] == value_dim,
           "SelfAttention: output shape mismatch.");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            attn_val->dtype(),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            attn_val->dtype(),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
        return;
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        metax::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            attn_val->dtype(),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
        return;
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
