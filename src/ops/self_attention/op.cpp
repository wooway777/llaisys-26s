#include "op.hpp"
#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void self_attention(tensor_t out, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(out, q, k, v);
    CHECK_SAME_DTYPE(out->dtype(), q->dtype(), k->dtype(), v->dtype());
    if (out->shape().size() != 3 || q->shape().size() != 3
        || k->shape().size() != 3 || v->shape().size() != 3
        || out->shape()[0] != q->shape()[0]
        || out->shape()[1] != q->shape()[1]
        || q->shape()[2] != k->shape()[2]
        || k->shape()[0] != v->shape()[0]
        || k->shape()[1] != v->shape()[1]
        || out->shape()[2] != v->shape()[2]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && q->isContiguous()
                       && k->isContiguous() && v->isContiguous(),
                   "Self-Attention: all tensors must be contiguous.");

    const size_t seq_len = out->shape()[0];
    const size_t heads = out->shape()[1];
    const size_t value_dim = out->shape()[2];
    const size_t key_dim = q->shape()[2];
    const size_t kv_heads = k->shape()[1];
    const size_t total_len = k->shape()[0];
    CHECK_ARGUMENT(kv_heads > 0 && heads % kv_heads == 0,
                   "Self-Attention: heads must be a multiple of KV heads.");
    CHECK_ARGUMENT(total_len >= seq_len,
                   "Self-Attention: total length must cover the query sequence.");

    llaisys::core::context().setDevice(q->deviceType(), q->deviceId());
    switch (q->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::self_attention(out->data(), q->data(), k->data(), v->data(),
                            q->dtype(), scale, seq_len, heads, kv_heads,
                            key_dim, value_dim, total_len);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::selfAttention(out->data(), q->data(), k->data(), v->data(),
                              q->dtype(), scale, seq_len, heads, kv_heads,
                              key_dim, value_dim, total_len,
                              llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
