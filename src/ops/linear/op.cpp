#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/linear_metax.hpp"
#endif


namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);

    CHECK_ARGUMENT(out->ndim() == 2, "Linear: out must be a 2D tensor.");
    CHECK_ARGUMENT(in->ndim() == 2, "Linear: in must be a 2D tensor.");
    CHECK_ARGUMENT(weight->ndim() == 2, "Linear: weight must be a 2D tensor.");

    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0], "Linear: out rows must match input rows.");
    CHECK_ARGUMENT(in->shape()[1] == weight->shape()[1], "Linear: input features must match weight features.");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0], "Linear: output features must match weight rows.");

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    const bool has_bias = bias != nullptr;
    if (has_bias) {
        CHECK_ARGUMENT(
            bias->deviceType() == out->deviceType() && bias->deviceId() == out->deviceId(),
            "Linear: bias must be on the same device.");
        CHECK_ARGUMENT(bias->ndim() == 1, "Linear: bias must be a 1D tensor.");
        CHECK_ARGUMENT(bias->shape()[0] == weight->shape()[0], "Linear: bias shape mismatch.");
        CHECK_ARGUMENT(bias->dtype() == out->dtype(), "Linear: bias dtype mismatch.");
    }

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "Linear: out, in and weight must be contiguous.");

    if (has_bias) {
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous.");
    }

    const std::byte *bias_data = has_bias ? bias->data() : nullptr;

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0]);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0]);

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0],
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
case LLAISYS_DEVICE_METAX:
    return metax::linear(
        out->data(),
        in->data(),
        weight->data(),
        bias_data,
        out->dtype(),
        in->shape()[0],
        in->shape()[1],
        weight->shape()[0],
        llaisys::core::context().runtime().stream());
#endif


    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops