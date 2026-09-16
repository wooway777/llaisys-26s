#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#include "nvidia/self_attention_nvidia.cuh"

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    CHECK_ARGUMENT(q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3 && attn_val->ndim() == 3,
                   "self_attention: all tensors must be 3D");

    const size_t qlen = q->shape()[0];
    const size_t nhead = q->shape()[1];
    const size_t dim = q->shape()[2];
    const size_t kvlen = k->shape()[0];
    const size_t nkvhead = k->shape()[1];
    CHECK_ARGUMENT(kvlen >= qlen, "self_attention: kv length must be >= q length");
    CHECK_ARGUMENT(nhead % nkvhead == 0, "self_attention: nhead must be divisible by nkvhead");
    CHECK_ARGUMENT(k->shape()[2] == dim && v->shape()[0] == kvlen && v->shape()[1] == nkvhead,
                   "self_attention: k/v shapes mismatch");
    CHECK_ARGUMENT(v->shape()[2] == dim, "self_attention: only dv == d is supported for now");
    CHECK_ARGUMENT(attn_val->shape()[0] == qlen && attn_val->shape()[1] == nhead
                       && attn_val->shape()[2] == v->shape()[2],
                   "self_attention: attn_val shape must be [qlen, nhead, dv]");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");

    llaisys::core::context().setDevice(q->deviceType(), q->deviceId());
    switch (q->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), q->dtype(),
                                   qlen, kvlen, nhead, nkvhead, dim, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), q->dtype(),
                                      qlen, kvlen, nhead, nkvhead, dim, scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
