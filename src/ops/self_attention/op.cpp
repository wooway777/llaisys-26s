#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/self_attention_cpu.hpp"
#include "llaisys.h"

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);

    auto q_shape = q->shape();
    auto k_shape = k->shape();
    auto v_shape = v->shape();

    ASSERT(q_shape.size() >= 3, "self_attention: q must be at least 3D (..., S, H, D)");
    ASSERT(k_shape.size() == q_shape.size(), "self_attention: k rank must match q rank");
    ASSERT(v_shape.size() == q_shape.size(), "self_attention: v rank must match q rank");

    size_t D = q_shape.back();                 
    size_t H_q = q_shape[q_shape.size() - 2]; 
    size_t H_kv = k_shape[k_shape.size() - 2]; 
    size_t S_q = q_shape[q_shape.size() - 3];  
    size_t S_kv = k_shape[k_shape.size() - 3]; 

    ASSERT(H_q % H_kv == 0, "self_attention: query heads must be a multiple of kv heads");

    ASSERT(k_shape.back() == D, "self_attention: k head dim must equal D");
    ASSERT(k_shape[k_shape.size() - 3] == S_kv, "self_attention: k seq len mismatch");
    ASSERT(v_shape.back() == D && v_shape[v_shape.size() - 3] == S_kv,
           "self_attention: v shape mismatch with k");

    ASSERT(attn_val->shape() == q_shape, "self_attention: output shape must match q shape");

    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous");

    size_t B = q->numel() / (S_q * H_q * D);
    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), B, S_q, S_kv, H_q, H_kv, D, scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), B, S_q, S_kv, H_q, H_kv, D, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops