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

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");
    CHECK_ARGUMENT(q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3 &&
                       attn_val->ndim() == 3,
                   "SelfAttention: all tensors must be rank 3.");

    size_t seqlen = attn_val->shape()[0];
    size_t nhead  = attn_val->shape()[1];
    size_t dv     = attn_val->shape()[2];

    size_t total_len = k->shape()[0];
    size_t nkvhead   = k->shape()[1];
    size_t d         = k->shape()[2];

    CHECK_ARGUMENT(total_len >= seqlen && total_len > 0 && nkvhead > 0 &&
                       nhead % nkvhead == 0,
                   "SelfAttention: invalid sequence lengths or head counts.");
    CHECK_ARGUMENT(q->shape()[0] == seqlen && q->shape()[1] == nhead &&
                       q->shape()[2] == d && v->shape()[0] == total_len &&
                       v->shape()[1] == nkvhead && v->shape()[2] == dv,
                   "SelfAttention: incompatible tensor shapes.");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   scale, attn_val->dtype(),
                                   seqlen, nhead, dv, total_len, nkvhead, d);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   scale, attn_val->dtype(),
                                   seqlen, nhead, dv, total_len, nkvhead, d);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(
            attn_val->data(), q->data(), k->data(), v->data(), scale,
            attn_val->dtype(), seqlen, nhead, dv, total_len, nkvhead, d,
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::self_attention(
            attn_val->data(), q->data(), k->data(), v->data(), scale,
            attn_val->dtype(), seqlen, nhead, dv, total_len, nkvhead, d,
            llaisys::core::context().runtime().stream());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
