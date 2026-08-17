#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/self_attention_metax.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/self_attention_corex.cuh"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    CHECK_ARGUMENT(attn_val->ndim() == 3 && q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3,
                   "SelfAttention: all tensors must be 3D.");

    const size_t query_len = q->shape()[0];
    const size_t kv_len = k->shape()[0];
    const size_t num_heads = q->shape()[1];
    const size_t num_kv_heads = k->shape()[1];
    const size_t head_dim = q->shape()[2];
    const size_t value_dim = v->shape()[2];
    CHECK_ARGUMENT(query_len > 0 && kv_len >= query_len, "SelfAttention: kv_len must be at least query_len and query_len must be positive.");
    CHECK_ARGUMENT(num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0,
                   "SelfAttention: num_heads must be divisible by num_kv_heads.");
    CHECK_ARGUMENT(head_dim > 0 && value_dim > 0, "SelfAttention: head dimensions must be positive.");
    CHECK_ARGUMENT(k->shape()[2] == head_dim, "SelfAttention: q and k head dimensions must match.");
    CHECK_ARGUMENT(v->shape()[0] == kv_len && v->shape()[1] == num_kv_heads,
                   "SelfAttention: k and v sequence/head dimensions must match.");
    CHECK_ARGUMENT(attn_val->shape()[0] == query_len && attn_val->shape()[1] == num_heads
                       && attn_val->shape()[2] == value_dim,
                   "SelfAttention: output shape must be [query_len, num_heads, value_dim].");
    CHECK_ARGUMENT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
                   "SelfAttention: all tensors must be contiguous.");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                   query_len, kv_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
    }

    core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                      attn_val->dtype(), query_len, kv_len, num_heads, num_kv_heads,
                                      head_dim, value_dim, scale,
                                      core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                     attn_val->dtype(), query_len, kv_len, num_heads, num_kv_heads,
                                     head_dim, value_dim, scale,
                                     core::context().runtime().stream());
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                     attn_val->dtype(), scale, query_len, kv_len, num_heads,
                                     num_kv_heads, head_dim, value_dim);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
