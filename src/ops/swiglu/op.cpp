#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/swiglu_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {

void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);

    CHECK_ARGUMENT(
        out->ndim() == 2
            && gate->ndim() == 2
            && up->ndim() == 2,
        "SwiGLU tensors must be 2D.");

    CHECK_SAME_SHAPE(
        out->shape(),
        gate->shape(),
        up->shape());

    CHECK_SAME_DTYPE(
        out->dtype(),
        gate->dtype(),
        up->dtype());

    CHECK_ARGUMENT(
        out->isContiguous()
            && gate->isContiguous()
            && up->isContiguous(),
        "SwiGLU tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::swiglu(
            out->data(),
            gate->data(),
            up->data(),
            out->dtype(),
            out->numel());
    }

    core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::swiglu(
            out->data(), gate->data(), up->data(), out->dtype(), out->numel());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::swiglu(
            out->data(), gate->data(), up->data(), out->dtype(), out->numel());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
