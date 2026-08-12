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

    CHECK_ARGUMENT(out->ndim() == 2, "RmsNorm: out must be a 2D tensor.");
    CHECK_ARGUMENT(in->ndim() == 2, "RmsNorm: in must be a 2D tensor.");
    CHECK_ARGUMENT(weight->ndim() == 1, "RmsNorm: weight must be a 1D tensor.");

    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0], "RmsNorm: out rows must match input rows.");
    CHECK_ARGUMENT(out->shape()[1] == in->shape()[1], "RmsNorm: out hidden size must match input hidden size.");
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1], "RmsNorm: weight size must match hidden size.");
    CHECK_ARGUMENT(in->shape()[1] > 0, "RmsNorm: hidden size must be greater than zero.");

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    ASSERT(
        out->isContiguous() && in->isContiguous() && weight->isContiguous(),
        "RmsNorm: all tensors must be contiguous.");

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
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps,
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
case LLAISYS_DEVICE_METAX:
    return metax::rms_norm(
        out->data(),
        in->data(),
        weight->data(),
        out->dtype(),
        in->shape()[0],
        in->shape()[1],
        eps,
        llaisys::core::context().runtime().stream());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
