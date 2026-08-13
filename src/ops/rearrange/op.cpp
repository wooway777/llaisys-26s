#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rearrange_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rearrange_nvidia.hpp"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/rearrange_iluvatar.hpp"
#endif

namespace llaisys::ops {
void rearrange(tensor_t out, tensor_t in) {
    CHECK_SAME_DEVICE(out, in);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(out->ndim() == in->ndim(), "Rearrange: shape rank mismatch.");
    for (size_t d = 0; d < out->ndim(); d++) {
        ASSERT(out->shape()[d] == in->shape()[d], "Rearrange: shape mismatch.");
    }
    // `out` is the contiguous destination; `in` may have arbitrary strides.
    ASSERT(out->isContiguous(), "Rearrange: output tensor must be contiguous.");

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rearrange(out->data(), in->data(), out->dtype(),
                              in->shape().data(), in->strides().data(), in->ndim());
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rearrange(out->data(), in->data(), out->dtype(),
                              in->shape().data(), in->strides().data(), in->ndim());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rearrange(out->data(), in->data(), out->dtype(),
                                 in->shape().data(), in->strides().data(), in->ndim());
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::rearrange(out->data(), in->data(), out->dtype(),
                                   in->shape().data(), in->strides().data(), in->ndim());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
