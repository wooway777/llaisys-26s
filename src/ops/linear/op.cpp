#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "Linear: out, in and weight must be contiguous.");
    if (bias) {
        ASSERT(bias->deviceType() == out->deviceType() && bias->deviceId() == out->deviceId(),
               "Linear: bias must be on the same device as out.");
        ASSERT(bias->dtype() == out->dtype(), "Linear: bias must have the same dtype as out.");
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous.");
    }

    size_t m = in->shape()[in->ndim() - 2];
    size_t k = in->shape()[in->ndim() - 1];
    size_t n = weight->shape()[weight->ndim() - 2];

    const std::byte *bias_data = bias ? bias->data() : nullptr;

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), m, n, k);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), m, n, k);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), m, n, k);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
