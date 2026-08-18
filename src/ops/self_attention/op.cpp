#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/self_attention_iluvatar.hpp"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    ASSERT(q->ndim() == 3, "SelfAttention: q must be 3D [qlen, nh, dk].");
    ASSERT(k->ndim() == 3, "SelfAttention: k must be 3D [kvlen, nkvh, dk].");
    ASSERT(v->ndim() == 3, "SelfAttention: v must be 3D [kvlen, nkvh, dv].");
    ASSERT(attn_val->ndim() == 3, "SelfAttention: attn_val must be 3D [qlen, nh, dv].");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");

    size_t qlen = q->shape()[0];
    size_t nh = q->shape()[1];
    size_t dk = q->shape()[2];

    size_t kvlen = k->shape()[0];
    size_t nkvh = k->shape()[1];
    ASSERT(k->shape()[2] == dk, "SelfAttention: k head dim must match q.");

    ASSERT(v->shape()[0] == kvlen && v->shape()[1] == nkvh,
           "SelfAttention: v must match k in kvlen and nkvh.");
    size_t dv = v->shape()[2];

    ASSERT(attn_val->shape()[0] == qlen && attn_val->shape()[1] == nh,
           "SelfAttention: attn_val must match q in qlen and nh.");
    ASSERT(attn_val->shape()[2] == dv, "SelfAttention: attn_val last dim must match dv.");

    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(nh % nkvh == 0, "SelfAttention: nh must be a multiple of nkvh (GQA).");

    // always support cpu calculation
    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, dk, dv);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, dk, dv);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                      attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, dk, dv);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                        attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, dk, dv);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
