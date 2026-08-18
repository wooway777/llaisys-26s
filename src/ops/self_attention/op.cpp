#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/self_attention_corex.cuh"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(q->shape().size() == 3 && k->shape().size() == 3 && v->shape().size() == 3, "self_attention: inputs must be 3D");
    ASSERT(attn_val->shape() == q->shape(), "self_attention: attn_val shape == q shape");
    ASSERT(q->shape()[2] == k->shape()[2] && k->shape()[2] == v->shape()[2], "self_attention: head_dim mismatch");
    ASSERT(q->shape()[1] % k->shape()[1] == 0, "self_attention: nh must be multiple of nkvh");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "self_attention: must be contiguous");

    const size_t qlen = q->shape()[0], kvlen = k->shape()[0], nh = q->shape()[1], nkvh = k->shape()[1], hd = q->shape()[2];

    // always support cpu calculation
    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                   qlen, kvlen, nh, nkvh, hd, scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                   qlen, kvlen, nh, nkvh, hd, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        auto stream = llaisys::core::context().runtime().stream();
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                      qlen, kvlen, nh, nkvh, hd, scale, stream);
    }
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        // 本接口断言 v 的最后一维 == hd，因此 value_dim 直接传 hd
        return corex::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                     attn_val->dtype(), scale, qlen, kvlen, nh, nkvh, hd, hd);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
