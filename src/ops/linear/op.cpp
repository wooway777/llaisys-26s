#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {

void linear(
    tensor_t out,
    tensor_t in,
    tensor_t weight,
    tensor_t bias
) {
    CHECK_SAME_DEVICE(out, in, weight);

    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
    }

    CHECK_ARGUMENT(
        out->ndim() == 2
            && in->ndim() == 2
            && weight->ndim() == 2,
        "Linear output, input and weight must be 2D."
    );

    CHECK_ARGUMENT(
        out->shape()[0] == in->shape()[0],
        "Linear output rows must match input rows."
    );

    CHECK_ARGUMENT(
        out->shape()[1] == weight->shape()[0],
        "Linear output features must match weight rows."
    );

    CHECK_ARGUMENT(
        in->shape()[1] == weight->shape()[1],
        "Linear input features must match weight columns."
    );

    CHECK_SAME_DTYPE(
        out->dtype(),
        in->dtype(),
        weight->dtype()
    );

    if (bias != nullptr) {
        CHECK_ARGUMENT(
            bias->ndim() == 1
                && bias->shape()[0] == weight->shape()[0],
            "Linear bias must have shape [out_features]."
        );

        CHECK_SAME_DTYPE(
            out->dtype(),
            bias->dtype()
        );
    }

    CHECK_ARGUMENT(
        out->isContiguous()
            && in->isContiguous()
            && weight->isContiguous()
            && (bias == nullptr || bias->isContiguous()),
        "Linear tensors must be contiguous."
    );

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias == nullptr ? nullptr : bias->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0]
        );
    }

    core::context().setDevice(
        out->deviceType(),
        out->deviceId()
    );

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(
            out->data(), in->data(), weight->data(),
            bias == nullptr ? nullptr : bias->data(), out->dtype(),
            in->shape()[0], in->shape()[1], weight->shape()[0]);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::linear(
            out->data(), in->data(), weight->data(),
            bias == nullptr ? nullptr : bias->data(), out->dtype(),
            in->shape()[0], in->shape()[1], weight->shape()[0]);
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
