#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous.");

    CHECK_ARGUMENT(q->ndim() == 3, "self_attention: q must be 3-D [qlen, n_head, d].");
    CHECK_ARGUMENT(k->ndim() == 3, "self_attention: k must be 3-D [kvlen, n_kv_head, d].");
    CHECK_ARGUMENT(attn_val->ndim() == 3, "self_attention: attn_val must be 3-D [qlen, n_head, dv].");
    CHECK_ARGUMENT(v->ndim() == 3, "self_attention: v must be 3-D [kvlen, n_kv_head, dv].");
    CHECK_ARGUMENT(q->shape()[0] == attn_val->shape()[0],
                   "self_attention: qlen must equal attn_val qlen.");
    CHECK_ARGUMENT(k->shape()[0] == v->shape()[0],
                   "self_attention: k and v must have the same kvlen.");
    CHECK_ARGUMENT(q->shape()[0] <= k->shape()[0],
                   "self_attention: causal attention requires qlen <= kvlen.");
    CHECK_ARGUMENT(q->shape()[2] == k->shape()[2],
                   "self_attention: dq(q->shape()[2]) must equal dk(k->shape()[2]).");
    CHECK_ARGUMENT(attn_val->shape()[2] == v->shape()[2],
                   "self_attention: attn_val->shape()[2] must equal dv(v->shape()[2]).");
    CHECK_ARGUMENT(v->shape()[1] == k->shape()[1],
                   "self_attention: n_kv_head(v->shape()[1]) must equal n_kv_head(k->shape()[1]).");
    CHECK_ARGUMENT(attn_val->shape()[1] == q->shape()[1],
                   "self_attention: attn_val->shape()[1] must equal n_head(q->shape()[1]).");
    const size_t qlen = q->shape()[0];
    const size_t kvlen = k->shape()[0];
    const size_t n_head = q->shape()[1];
    const size_t n_kv_head = k->shape()[1];
    CHECK_ARGUMENT(n_head % n_kv_head == 0, "self_attention: n_head % n_kv_head must be zero.");

    // scale is a scalar float passed by value, so it does not need a dtype check.
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    const size_t d = q->shape()[2];
    const size_t dv = v->shape()[2];

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                         attn_val->dtype(), scale, qlen, kvlen,
                         n_head, n_kv_head, d, dv);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                      attn_val->dtype(), scale, qlen, kvlen,
                                      n_head, n_kv_head, d, dv);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
