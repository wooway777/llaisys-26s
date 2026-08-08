#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_cuda.hpp"
#endif

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3 && attn_val->ndim() == 3,
           "self_attention: all tensors must be 3D");

    const size_t query_length = q->shape()[0];
    const size_t key_length = k->shape()[0];
    const size_t query_heads = q->shape()[1];
    const size_t key_heads = k->shape()[1];
    const size_t head_dim = q->shape()[2];
    const size_t value_dim = v->shape()[2];
    ASSERT(query_length <= key_length && query_heads % key_heads == 0,
           "self_attention: invalid query/key lengths or head counts");
    ASSERT(k->shape()[2] == head_dim && v->shape()[1] == key_heads,
           "self_attention: invalid key/value shapes");
    ASSERT((attn_val->shape() == std::vector<size_t>{query_length, query_heads, value_dim}),
           "self_attention: invalid output shape");
    ASSERT(q->isContiguous() && k->isContiguous() && v->isContiguous() && attn_val->isContiguous(),
           "self_attention: all tensors must be contiguous");

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(), attn_val->dtype(),
                                   query_length, key_length, query_heads, key_heads,
                                   head_dim, value_dim, scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
#ifdef ENABLE_NVIDIA_API
    if (attn_val->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                      attn_val->dtype(), query_length, key_length,
                                      query_heads, key_heads, head_dim, value_dim, scale);
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
