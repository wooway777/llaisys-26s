#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_cuda.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    ASSERT(out->dtype() == in->dtype() && out->dtype() == weight->dtype(),
           "linear: out, in and weight must have the same dtype");
    ASSERT(in->ndim() == 2 && weight->ndim() == 2 && out->ndim() == 2,
           "linear: out, in and weight must be 2D");
    ASSERT(in->shape()[1] == weight->shape()[1] && in->shape()[0] == out->shape()[0]
               && weight->shape()[0] == out->shape()[1],
           "linear: invalid input, weight or output shape");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "linear: out, in and weight must be contiguous");

    if (bias) {
        CHECK_SAME_DEVICE(out, bias);
        ASSERT(bias->dtype() == out->dtype(), "linear: bias must have the same dtype");
        ASSERT(bias->ndim() == 1 && bias->shape()[0] == weight->shape()[0],
               "linear: invalid bias shape");
        ASSERT(bias->isContiguous(), "linear: bias must be contiguous");
    }

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr,
                           out->dtype(), in->shape()[0], in->shape()[1], weight->shape()[0]);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
#ifdef ENABLE_NVIDIA_API
    if (out->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::linear(out->data(), in->data(), weight->data(),
                              bias ? bias->data() : nullptr, out->dtype(),
                              in->shape()[0], in->shape()[1], weight->shape()[0]);
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
