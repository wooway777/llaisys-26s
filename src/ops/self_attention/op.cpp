#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/self_attention_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/self_attention_metax.hpp"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous.");

    const auto &q_shape = q->shape();
    const auto &k_shape = k->shape();
    const auto &v_shape = v->shape();
    const auto &out_shape = attn_val->shape();

    ASSERT(q_shape.size() == 3, "self_attention: q must be 3D (seqlen, nhead, d).");
    ASSERT(k_shape.size() == 3, "self_attention: k must be 3D (total_len, nkvhead, d).");
    ASSERT(v_shape.size() == 3, "self_attention: v must be 3D (total_len, nkvhead, dv).");
    ASSERT(out_shape.size() == 3, "self_attention: output must be 3D (seqlen, nhead, dv).");

    size_t seqlen = q_shape[0];
    size_t nhead = q_shape[1];
    size_t d = q_shape[2];

    size_t total_len = k_shape[0];
    size_t nkvhead = k_shape[1];

    ASSERT(k_shape[2] == d, "self_attention: k feature dimension must equal q feature dimension d.");
    ASSERT(v_shape[0] == total_len && v_shape[1] == nkvhead,
           "self_attention: v must have shape (total_len, nkvhead, dv).");
    ASSERT(nhead % nkvhead == 0, "self_attention: nhead must be divisible by nkvhead.");
    ASSERT(total_len >= seqlen, "self_attention: total_len must be >= seqlen.");

    size_t dv = v_shape[2];
    ASSERT(out_shape[0] == seqlen && out_shape[1] == nhead && out_shape[2] == dv,
           "self_attention: output shape must be (seqlen, nhead, dv).");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), scale,
                                   attn_val->dtype(), seqlen, nhead, d, total_len, nkvhead, dv);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), scale, attn_val->dtype(), seqlen, nhead, d, total_len, nkvhead, dv);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::self_attention(attn_val->data(), q->data(), k->data(), v->data(), scale, attn_val->dtype(), seqlen, nhead, d, total_len, nkvhead, dv);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::self_attention(attn_val->data(), q->data(), k->data(), v->data(), scale, attn_val->dtype(), seqlen, nhead, d, total_len, nkvhead, dv);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
