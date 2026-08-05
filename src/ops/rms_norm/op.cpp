#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif
#ifdef ENABLE_MOORE_API
#include "moore/rms_norm_moore.hpp"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_ARGUMENT(out->ndim() == 2, "RmsNorm: out must be 2D");
    CHECK_ARGUMENT(in->ndim() == 2, "RmsNorm: input must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 1, "RmsNorm: weight must be 1D");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1], "RmsNorm: weight shape mismatch");
    CHECK_ARGUMENT(out->dtype() == in->dtype(), "RmsNorm: out dtype must match input");
    CHECK_ARGUMENT(weight->dtype() == in->dtype(), "RmsNorm: weight dtype must match input");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "RmsNorm: all tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            in->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            in->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            in->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
#endif
#ifdef ENABLE_MOORE_API
    case LLAISYS_DEVICE_MOORE:
        return moore::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            in->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
