#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif
#ifdef ENABLE_MOORE_API
#include "moore/self_attention_moore.hpp"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_ARGUMENT(attn_val->ndim() == 3, "SelfAttention: attn_val must be 3D");
    CHECK_ARGUMENT(q->ndim() == 3, "SelfAttention: q must be 3D");
    CHECK_ARGUMENT(k->ndim() == 3, "SelfAttention: k must be 3D");
    CHECK_ARGUMENT(v->ndim() == 3, "SelfAttention: v must be 3D");

    size_t qlen = q->shape()[0];
    size_t kvlen = k->shape()[0];
    size_t n_heads = q->shape()[1];
    size_t n_kv_heads = k->shape()[1];
    size_t head_dim = q->shape()[2];

    CHECK_ARGUMENT(v->shape()[0] == kvlen, "SelfAttention: v kv length mismatch");
    CHECK_ARGUMENT(v->shape()[1] == n_kv_heads, "SelfAttention: v kv head mismatch");
    CHECK_ARGUMENT(v->shape()[2] == head_dim, "SelfAttention: v head dim mismatch");
    CHECK_ARGUMENT(k->shape()[2] == head_dim, "SelfAttention: k head dim mismatch");
    CHECK_ARGUMENT(attn_val->shape()[0] == qlen, "SelfAttention: out q length mismatch");
    CHECK_ARGUMENT(attn_val->shape()[1] == n_heads, "SelfAttention: out head mismatch");
    CHECK_ARGUMENT(attn_val->shape()[2] == head_dim, "SelfAttention: out head dim mismatch");
    CHECK_ARGUMENT(kvlen >= qlen, "SelfAttention: kv length must be >= q length");
    CHECK_ARGUMENT(n_heads % n_kv_heads == 0, "SelfAttention: n_heads must be divisible by n_kv_heads");

    CHECK_ARGUMENT(attn_val->dtype() == q->dtype(), "SelfAttention: out dtype must match q");
    CHECK_ARGUMENT(k->dtype() == q->dtype(), "SelfAttention: k dtype must match q");
    CHECK_ARGUMENT(v->dtype() == q->dtype(), "SelfAttention: v dtype must match q");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "SelfAttention: all tensors must be contiguous.");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
#endif
#ifdef ENABLE_MOORE_API
    case LLAISYS_DEVICE_MOORE:
        return moore::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
