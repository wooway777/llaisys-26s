#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.cuh"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    ASSERT(out->isContiguous(), "Linear: out must be contiguous.");
    ASSERT(in->isContiguous(), "Linear: in must be contiguous.");
    ASSERT(weight->isContiguous(), "Linear: weight must be contiguous.");
    ASSERT(in->shape().size() == 2, "Linear: in must be 2D.");
    ASSERT(weight->shape().size() == 2, "Linear: weight must be 2D.");
    ASSERT(in->shape()[1] == weight->shape()[1], "Linear: in_dim mismatch.");

    size_t batch = in->shape()[0];
    size_t in_dim = in->shape()[1];
    size_t out_dim = weight->shape()[0];

    std::byte *bias_data = bias ? bias->data() : nullptr;

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data,
                          out->dtype(), batch, in_dim, out_dim);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data,
                          out->dtype(), batch, in_dim, out_dim);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias_data,
                             out->dtype(), batch, in_dim, out_dim);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
