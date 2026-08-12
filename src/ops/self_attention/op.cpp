#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {

void self_attention(
    tensor_t attn_val,
    tensor_t q,
    tensor_t k,
    tensor_t v,
    float scale
) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);

    CHECK_ARGUMENT(
        attn_val->ndim() == 3
            && q->ndim() == 3
            && k->ndim() == 3
            && v->ndim() == 3,
        "Self-Attention tensors must be 3D."
    );

    CHECK_SAME_DTYPE(
        attn_val->dtype(),
        q->dtype(),
        k->dtype(),
        v->dtype()
    );

    CHECK_ARGUMENT(
        q->shape()[0] > 0
            && q->shape()[1] > 0
            && q->shape()[2] > 0,
        "Self-Attention query dimensions must be positive."
    );

    CHECK_ARGUMENT(
        k->shape()[0] == v->shape()[0],
        "Self-Attention K and V lengths must match."
    );

    CHECK_ARGUMENT(
        k->shape()[1] == v->shape()[1],
        "Self-Attention K and V head counts must match."
    );

    CHECK_ARGUMENT(
        q->shape()[2] == k->shape()[2],
        "Self-Attention Q and K dimensions must match."
    );

    CHECK_ARGUMENT(
        k->shape()[0] >= q->shape()[0],
        "Self-Attention KV length must not be smaller than query length."
    );

    CHECK_ARGUMENT(
        k->shape()[1] > 0
            && q->shape()[1] % k->shape()[1] == 0,
        "Query head count must be divisible by KV head count."
    );

    CHECK_ARGUMENT(
        attn_val->shape()[0] == q->shape()[0]
            && attn_val->shape()[1] == q->shape()[1]
            && attn_val->shape()[2] == v->shape()[2],
        "Self-Attention output shape is invalid."
    );

    CHECK_ARGUMENT(
        scale > 0.0f,
        "Self-Attention scale must be positive."
    );

    CHECK_ARGUMENT(
        attn_val->isContiguous()
            && q->isContiguous()
            && k->isContiguous()
            && v->isContiguous(),
        "Self-Attention tensors must be contiguous."
    );

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            q->shape()[0],
            k->shape()[0],
            q->shape()[1],
            k->shape()[1],
            q->shape()[2],
            v->shape()[2],
            scale
        );
    }

    core::context().setDevice(
        attn_val->deviceType(),
        attn_val->deviceId()
    );

#ifdef ENABLE_NVIDIA_API
    if (attn_val->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::self_attention(
            attn_val->data(), q->data(), k->data(), v->data(), q->dtype(),
            q->shape()[0], k->shape()[0], q->shape()[1], k->shape()[1],
            q->shape()[2], v->shape()[2], scale);
    }
#endif
#ifdef ENABLE_METAX_API
    if (attn_val->deviceType() == LLAISYS_DEVICE_METAX) {
        return metax::self_attention(
            attn_val->data(), q->data(), k->data(), v->data(), q->dtype(),
            q->shape()[0], k->shape()[0], q->shape()[1], k->shape()[1],
            q->shape()[2], v->shape()[2], scale);
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}

} // namespace llaisys::ops
