#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/swiglu_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/swiglu_nvidia.hpp"
#endif
namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype());
    CHECK_SAME_DTYPE(out->dtype(), up->dtype());
    CHECK_ARGUMENT(gate->ndim() == 2, "Swiglu: gate must be a 2D tensor.");
    CHECK_ARGUMENT(up->ndim() == 2, "Swiglu: up must be a 2D tensor.");
    CHECK_ARGUMENT(out->ndim() == 2, "Swiglu: out must be a 2D tensor.");
    CHECK_ARGUMENT(out->shape()[0] == gate->shape()[0] && out->shape()[0] == up->shape()[0], "Swiglu: out, gate and up must have the same shape.");
    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(), "Swiglu: all tensors must be contiguous.");
    if(gate->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(), out->numel());
    }
    llaisys::core::context().setDevice(gate->deviceType(), gate->deviceId());
    switch (out->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(), out->numel());
        #ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::swiglu(out->data(), gate->data(), up->data(), out->dtype(), out->numel());
        #endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
}// namespace llaisys::ops

