#include "op.hpp"
#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_ARGUMENT(out != nullptr && in != nullptr && weight != nullptr && bias != nullptr,
                   "Linear: output, input, weight and bias are required.");
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (bias != nullptr) {
        if (out->deviceType() != bias->deviceType() || out->deviceId() != bias->deviceId()) {
            EXCEPTION_DEVICE_MISMATCH;
        }
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }

    if (out->shape().size() != 2 || in->shape().size() != 2
        || weight->shape().size() != 2
        || (bias != nullptr && bias->shape().size() != 1)
        || in->shape()[1] != weight->shape()[1]
        || (bias != nullptr && bias->shape()[0] != weight->shape()[0])
        || in->shape()[0] != out->shape()[0]
        || weight->shape()[0] != out->shape()[1]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous()
                       && (bias == nullptr || bias->isContiguous()),
                   "Linear: all tensors must be contiguous.");

    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    std::byte *bias_data = bias->data();
    switch (weight->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::linear(out->data(), in->data(), weight->data(), bias_data,
                    weight->dtype(), in->shape()[0], in->shape()[1], out->shape()[1]);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::linear(out->data(), in->data(), weight->data(), bias_data,
                       weight->dtype(), in->shape()[0], in->shape()[1],
                       out->shape()[1], weight->deviceId(),
                       llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
