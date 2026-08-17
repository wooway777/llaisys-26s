#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/swiglu_cpu.hpp"

namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    CHECK_SAME_SHAPE(out->shape(), gate->shape(), up->shape());

    CHECK_ARGUMENT(out->ndim() == 2, "SwiGLU output must be a 2D tensor");
    CHECK_ARGUMENT(gate->ndim() == 2, "SwiGLU gate must be a 2D tensor");
    CHECK_ARGUMENT(up->ndim() == 2, "SwiGLU up tensor must be a 2D tensor");
    CHECK_ARGUMENT(out->isContiguous() && gate->isContiguous() && up->isContiguous(),
        "SwiGLU tensors must be contiguous");

    core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::swiglu(
            out->data(),
            gate->data(),
            up->data(),
            out->dtype(),
            out->numel());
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
