#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    CHECK_ARGUMENT(out->ndim() == 2 && 
    in->ndim() == 2 && 
    weight->ndim() == 2,
    "output, input, and weight tensors must be 2D");
    CHECK_ARGUMENT(in->shape()[1] == weight->shape()[1], "Linear input width must match weight width");
    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0], "Linear output rows must match input rows");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0], "Linear output width must match weight rows");

    if (bias != nullptr) {
        CHECK_ARGUMENT(
            bias->deviceType() == out->deviceType() && bias->deviceId() == out->deviceId(),
            "Linear bias must be on the same device as the other tensors");
        CHECK_ARGUMENT(bias->dtype() == out->dtype(), "Linear bias dtype must match output dtype");
        CHECK_ARGUMENT(bias->ndim() == 1, "Linear bias must be a 1D tensor");
        CHECK_ARGUMENT(bias->shape()[0] == weight->shape()[0], "Linear bias size must match output width");
        CHECK_ARGUMENT(bias->isContiguous(), "Linear bias must be contiguous");
    }

    CHECK_ARGUMENT(
        out->isContiguous() && in->isContiguous() && weight->isContiguous(),
        "Linear tensors must be contiguous");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias == nullptr ? nullptr : bias->data(),
            out->dtype(),
            in->shape()[0],
            weight->shape()[0],
            in->shape()[1]);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias == nullptr ? nullptr : bias->data(),
            out->dtype(),
            in->shape()[0],
            weight->shape()[0],
            in->shape()[1]);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
