#include "op.hpp"
#include "cpu/self_attention_cpu.hpp"

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    if (attn_val->shape().size() != 3 || q->shape().size() != 3 || k->shape().size() != 3 || v->shape().size() != 3) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (attn_val->shape()[0] != q->shape()[0] || attn_val->shape()[1] != q->shape()[1] || q->shape()[2] != k->shape()[2] || k->shape()[1] != v->shape()[1] || attn_val->shape()[2] != v->shape()[2]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "Self-Attention: all tensors must be contiguous.");
    size_t seq_len = attn_val->shape()[0], n_head = attn_val->shape()[1], dv = attn_val->shape()[2],
           d = q->shape()[2], nkv_head = k->shape()[1], total_len = k->shape()[0];
    CHECK_ARGUMENT(n_head % nkv_head == 0, "Self-Attention: n_head must be a multiple of nkv_head.");
    llaisys::core::context().setDevice(q->deviceType(), q->deviceId());
    switch (q->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), q->dtype(), scale, seq_len, n_head, nkv_head, d, dv, total_len);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
