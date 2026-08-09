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
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype());
    CHECK_SAME_DTYPE(attn_val->dtype(), k->dtype());
    CHECK_SAME_DTYPE(attn_val->dtype(), v->dtype());
    CHECK_ARGUMENT(q->ndim() == 3, "SelfAttention: q must be a 3D tensor.");
    CHECK_ARGUMENT(k->ndim() == 3, "SelfAttention: k must be a 3D tensor.");
    CHECK_ARGUMENT(v->ndim() == 3, "SelfAttention: v must be a 3D tensor.");
    CHECK_ARGUMENT(attn_val->ndim() == 3, "SelfAttention: attn_val must be a 3D tensor.");
    size_t q_len = q->shape()[0];
    size_t kv_len = k->shape()[0];
    size_t n_heads = q->shape()[1];
    size_t n_kv_heads = k->shape()[1];
    size_t head_dim = q->shape()[2];
    size_t value_dim = v->shape()[2];
    CHECK_ARGUMENT(head_dim >= 1, "SelfAttention: head_dim must be greater than 0.");
    CHECK_ARGUMENT(value_dim >= 1, "SelfAttention: value_dim must be greater than 0.");
    CHECK_ARGUMENT(n_heads % n_kv_heads == 0, "SelfAttention: n_heads must be divisible by n_kv_heads.");
    CHECK_ARGUMENT(kv_len >= q_len, "SelfAttention: kv_len must be greater than or equal to q_len.");
    CHECK_ARGUMENT(attn_val->shape()[0] == q_len && attn_val->shape()[1] == n_heads && attn_val->shape()[2] == value_dim, "SelfAttention: attn_val shape must be [q_len, n_heads, value_dim].");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "SelfAttention: all tensors must be contiguous.");
    llaisys::core::context().setDevice(q->deviceType(), q->deviceId());
    switch (q->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
#ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
#endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
