#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.cuh"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    ASSERT(attn_val->isContiguous(), "SelfAttention: attn_val must be contiguous.");
    ASSERT(q->isContiguous(), "SelfAttention: q must be contiguous.");
    ASSERT(k->isContiguous(), "SelfAttention: k must be contiguous.");
    ASSERT(v->isContiguous(), "SelfAttention: v must be contiguous.");
    ASSERT(q->shape().size() == 3, "SelfAttention: q must be 3D [qlen, nh, d].");
    ASSERT(k->shape().size() == 3, "SelfAttention: k must be 3D [kvlen, nkvh, d].");
    ASSERT(v->shape().size() == 3, "SelfAttention: v must be 3D [kvlen, nkvh, d].");

    size_t qlen = q->shape()[0];
    size_t nh = q->shape()[1];
    size_t d = q->shape()[2];
    size_t kvlen = k->shape()[0];
    size_t nkvh = k->shape()[1];

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                  attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, d);
    }

    core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                  attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, d);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                     attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, d);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
