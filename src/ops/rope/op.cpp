#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/rope_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/rope_metax.hpp"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);

    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "rope: pos_ids must have dtype int64.");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "rope: all tensors must be contiguous.");

    const auto &in_shape  = in->shape();
    const auto &out_shape = out->shape();
    const auto &pos_shape = pos_ids->shape();

    ASSERT(in_shape.size() == 3, "rope: input must be 3D (seqlen, nhead, d).");
    ASSERT(out_shape.size() == 3, "rope: output must be 3D.");
    ASSERT(pos_shape.size() == 1, "rope: pos_ids must be 1D (seqlen).");

    size_t seqlen = in_shape[0];
    size_t nhead  = in_shape[1];
    size_t d      = in_shape[2];

    ASSERT(out_shape[0] == seqlen && out_shape[1] == nhead && out_shape[2] == d, "rope: output shape must match input shape.");
    ASSERT(pos_shape[0] == seqlen, "rope: pos_ids length must equal seqlen.");

    ASSERT(d % 2 == 0, "rope: feature dimension d must be even.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(),
                         reinterpret_cast<const int64_t*>(pos_ids->data()),
                         theta, out->dtype(), seqlen, nhead, d);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), reinterpret_cast<const int64_t*>(pos_ids->data()), theta, out->dtype(), seqlen, nhead, d);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::rope(out->data(), in->data(), reinterpret_cast<const int64_t*>(pos_ids->data()), theta, out->dtype(), seqlen, nhead, d);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rope(out->data(), in->data(), reinterpret_cast<const int64_t*>(pos_ids->data()), theta, out->dtype(), seqlen, nhead, d);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
