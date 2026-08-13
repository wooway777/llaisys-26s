#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/rope_iluvatar.hpp"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    ASSERT(in->ndim() == 3, "RoPE: input must be 3D [seqlen, nhead, d].");
    ASSERT(out->ndim() == 3, "RoPE: output must be 3D [seqlen, nhead, d].");
    ASSERT(pos_ids->ndim() == 1, "RoPE: pos_ids must be 1D [seqlen].");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "RoPE: all tensors must be contiguous.");

    size_t seqlen = in->shape()[0];
    size_t nhead = in->shape()[1];
    size_t d = in->shape()[2];
    ASSERT(d % 2 == 0, "RoPE: head dimension must be even.");
    ASSERT(out->shape()[0] == seqlen && out->shape()[1] == nhead && out->shape()[2] == d,
           "RoPE: output shape must match input.");
    ASSERT(pos_ids->shape()[0] == seqlen, "RoPE: pos_ids length must match seqlen.");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids must be int64.");

    const int64_t *pos_ptr = reinterpret_cast<const int64_t *>(pos_ids->data());

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ptr, out->dtype(),
                         seqlen, nhead, d, theta);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(), in->data(), pos_ptr, out->dtype(),
                         seqlen, nhead, d, theta);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), pos_ptr, out->dtype(),
                            seqlen, nhead, d, theta);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::rope(out->data(), in->data(), pos_ptr, out->dtype(),
                              seqlen, nhead, d, theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
