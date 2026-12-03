#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <cmath>
#include <limits>
#include <vector>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
namespace {

void self_attention_impl(std::byte *attn_val,
                         const std::byte *q,
                         const std::byte *k,
                         const std::byte *v,
                         llaisysDataType_t dtype,
                         size_t qlen,
                         size_t nh,
                         size_t nkvh,
                         size_t hd,
                         size_t kvlen,
                         size_t dv,
                         float scale) {
    const size_t group = nh / nkvh;
    std::vector<float> scores(kvlen);

    for (size_t qi = 0; qi < qlen; qi++) {
        for (size_t h = 0; h < nh; h++) {
            size_t kh = h / group;
            size_t limit = kvlen - qlen + qi;
            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t kj = 0; kj <= limit; kj++) {
                float acc = 0.0f;
                size_t q_base = (qi * nh + h) * hd;
                size_t k_base = (kj * nkvh + kh) * hd;
                for (size_t d = 0; d < hd; d++) {
                    acc += read_float(q, dtype, q_base + d) * read_float(k, dtype, k_base + d);
                }
                acc *= scale;
                scores[kj] = acc;
                if (acc > max_score) {
                    max_score = acc;
                }
            }

            float denom = 0.0f;
            for (size_t kj = 0; kj <= limit; kj++) {
                denom += std::exp(scores[kj] - max_score);
            }

            for (size_t dv_i = 0; dv_i < dv; dv_i++) {
                float out_acc = 0.0f;
                for (size_t kj = 0; kj <= limit; kj++) {
                    float weight = std::exp(scores[kj] - max_score) / denom;
                    size_t v_base = (kj * nkvh + kh) * dv;
                    out_acc += weight * read_float(v, dtype, v_base + dv_i);
                }
                size_t out_base = (qi * nh + h) * dv;
                write_float(attn_val, dtype, out_base + dv_i, out_acc);
            }
        }
    }
}

} // namespace

void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    CHECK_ARGUMENT(attn_val->ndim() == 3 && q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3, "self_attention expects 3D tensors");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(), "self_attention: tensors must be contiguous.");
    CHECK_ARGUMENT(attn_val->shape()[0] == q->shape()[0], "attention output length must match query length");
    CHECK_ARGUMENT(attn_val->shape()[1] == q->shape()[1], "attention output head count must match query head count");
    CHECK_ARGUMENT(attn_val->shape()[2] == v->shape()[2], "attention output width must match value width");
    CHECK_ARGUMENT(q->shape()[2] == k->shape()[2], "query/key head dimensions must match");
    CHECK_ARGUMENT(k->shape()[1] == v->shape()[1], "key/value head counts must match");
    CHECK_ARGUMENT(k->shape()[0] == v->shape()[0], "key/value sequence lengths must match");
    CHECK_ARGUMENT(q->shape()[1] % k->shape()[1] == 0, "query heads must be a multiple of key/value heads");
    CHECK_ARGUMENT(k->shape()[0] >= q->shape()[0], "key/value cache length must be at least query length");

    const size_t qlen = q->shape()[0];
    const size_t nh = q->shape()[1];
    const size_t nkvh = k->shape()[1];
    const size_t hd = q->shape()[2];
    const size_t kvlen = k->shape()[0];
    const size_t dv = v->shape()[2];

    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return self_attention_impl(
            attn_val->data(),
            q->data(),
            k->data(),
            v->data(),
            q->dtype(),
            qlen,
            nh,
            nkvh,
            hd,
            kvlen,
            dv,
            scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return self_attention(attn_val, q, k, v, scale);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val, q, k, v, scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
