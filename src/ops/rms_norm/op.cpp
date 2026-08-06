#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rms_norm_metax.hpp"
#endif


namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    ASSERT(out->ndim() == 2, "RMSNorm: out must be 2D.");
    ASSERT(in->ndim() == 2, "RMSNorm: input must be 2D.");
    ASSERT(weight->ndim() == 1, "RMSNorm: weight must be 1D.");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    ASSERT(weight->shape()[0] == in->shape()[1],
           "RMSNorm: weight size must match the input row size.");
    ASSERT(in->shape()[1] > 0, "RMSNorm: input rows must not be empty.");
    ASSERT(eps >= 0.0f, "RMSNorm: eps must be non-negative.");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "RMSNorm: all tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
        return;
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        metax::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
        return;
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
