#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/linear_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.cuh"
#endif
#ifdef ENABLE_MACA_API
#include "maca/linear_maca.cuh"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    const std::byte *bias_data = bias ? bias->data() : nullptr;
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "Linear: all tensors must be contiguous.");
    if (bias) {
        CHECK_SAME_DEVICE(out, bias);
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
        ASSERT(bias->isContiguous(), "Linear: bias tensor must be contiguous.");
    }
    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(),
        bias_data, out->dtype(), in->shape()[0], weight->shape()[0],
          in->shape()[1]);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(),
         bias_data, out->dtype(), in->shape()[0], weight->shape()[0],
          in->shape()[1]);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), in->shape()[0], weight->shape()[0], in->shape()[1]);
#endif
#ifdef ENABLE_MACA_API
    case LLAISYS_DEVICE_MACA:
        return maca::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), in->shape()[0], weight->shape()[0], in->shape()[1]);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
