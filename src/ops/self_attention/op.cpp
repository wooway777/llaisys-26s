#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API)
#include "nvidia/self_attention_nvidia.hpp"
#endif

namespace llaisys::ops {

void self_attention(
    tensor_t attn_val,
    tensor_t q,
    tensor_t k,
    tensor_t v,
    float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_ARGUMENT(q->ndim() == 3 && k->ndim() == 3 &&
                        v->ndim() == 3 && attn_val->ndim() == 3,
                    "self_attention tensors must be 3D");
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    const size_t q_len = q->shape()[0];
    const size_t kv_len = k->shape()[0];
    const size_t n_heads = q->shape()[1];
    const size_t kv_heads = k->shape()[1];
    const size_t head_dim = q->shape()[2];
    const size_t value_dim = v->shape()[2];

    CHECK_ARGUMENT(kv_len >= q_len,
                    "self_attention key length must be at least query length");
    CHECK_ARGUMENT(k->shape()[2] == head_dim,
                    "self_attention query/key head dimension mismatch");
    CHECK_ARGUMENT(v->shape()[0] == kv_len &&
                        v->shape()[1] == kv_heads,
                    "self_attention key/value shape mismatch");
    CHECK_ARGUMENT(n_heads % kv_heads == 0,
                    "self_attention query heads must divide evenly by KV heads");
    CHECK_ARGUMENT(attn_val->shape()[0] == q_len &&
                        attn_val->shape()[1] == n_heads &&
                        attn_val->shape()[2] == value_dim,
                    "self_attention output shape mismatch");

    ASSERT(attn_val->isContiguous() && q->isContiguous() &&
                k->isContiguous() && v->isContiguous(),
            "SelfAttention: all tensors must be contiguous.");

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                   q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                      q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                      q_len, kv_len, n_heads, kv_heads, head_dim, value_dim, scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
