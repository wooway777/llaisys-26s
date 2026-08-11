#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.cuh"
#endif
#ifdef ENABLE_MACA_API
#include "maca/self_attention_maca.cuh"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    ASSERT(attn_val->ndim() == 3 && q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3,
           "SelfAttention: attn_val, q, k and v must be 3D.");
    CHECK_SAME_SHAPE(attn_val->shape(), q->shape());
    ASSERT(k->shape()[0] == v->shape()[0], "SelfAttention: key and value lengths must match.");
    ASSERT(k->shape()[1] == v->shape()[1], "SelfAttention: key and value head counts must match.");
    ASSERT(k->shape()[2] == q->shape()[2] && v->shape()[2] == q->shape()[2],
           "SelfAttention: q, k and v must share the same head dimension.");
    ASSERT(q->shape()[1] > 0 && k->shape()[1] > 0, "SelfAttention: head counts must be positive.");
    ASSERT(q->shape()[2] > 0, "SelfAttention: head dimension must be positive.");
    ASSERT(q->shape()[1] % k->shape()[1] == 0,
           "SelfAttention: query heads must be divisible by kv heads.");
    ASSERT(scale > 0.0f, "SelfAttention: scale must be positive.");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");

    const size_t qlen = q->shape()[0];
    const size_t kvlen = k->shape()[0];
    const size_t nhead = q->shape()[1];
    const size_t nkvhead = k->shape()[1];
    const size_t head_dim = q->shape()[2];
    const size_t value_dim = v->shape()[2];

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), qlen, kvlen, nhead, nkvhead, head_dim,
                                   value_dim, scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), qlen, kvlen, nhead, nkvhead, head_dim,
                                   value_dim, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(), qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
#endif
#ifdef ENABLE_MACA_API
    case LLAISYS_DEVICE_MACA:
        return maca::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(), qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
