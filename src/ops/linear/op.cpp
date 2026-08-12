#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"
#if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API)
#include "nvidia/linear_nvidia.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    // TO_BE_IMPLEMENTED();
    CHECK_ARGUMENT(out != nullptr && in != nullptr && weight != nullptr,
                    "linear tensors must not be null");
    CHECK_SAME_DEVICE(out, in, weight);
    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
    }

    CHECK_ARGUMENT(in->ndim() == 2, "linear input must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 2, "linear weight must be 2D");
    CHECK_ARGUMENT(out->ndim() == 2, "linear output must be 2D");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    const size_t rows = in->shape()[0];
    const size_t in_features = in->shape()[1];
    const size_t out_features = weight->shape()[0];

    CHECK_ARGUMENT(weight->shape()[1] == in_features,
                    "linear input feature size mismatch");
    CHECK_ARGUMENT(out->shape()[0] == rows &&
                        out->shape()[1] == out_features,
                    "linear output shape mismatch");

    if (bias != nullptr) {
        CHECK_ARGUMENT(bias->ndim() == 1 &&
                            bias->shape()[0] == out_features,
                        "linear bias shape mismatch");
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }

    ASSERT(out->isContiguous() && in->isContiguous() &&
                weight->isContiguous() &&
                (bias == nullptr || bias->isContiguous()),
            "Linear: all tensors must be contiguous.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), bias == nullptr ? nullptr : bias->data(),
                           out->dtype(), rows, in_features, out_features);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias == nullptr ? nullptr : bias->data(),
                              out->dtype(), rows, in_features, out_features);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias == nullptr ? nullptr : bias->data(),
                              out->dtype(), rows, in_features, out_features);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
