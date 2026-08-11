#include "op.hpp"
#include "cpu/swiglu_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_SHAPE(out->shape(), gate->shape(), up->shape());
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    if (out->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && gate->isContiguous() && up->isContiguous(),
                   "SwiGLU: all tensors must be contiguous.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(),
                    out->shape()[0], out->shape()[1]);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::swiglu(out->data(), gate->data(), up->data(), out->dtype(),
                       out->numel(), llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
