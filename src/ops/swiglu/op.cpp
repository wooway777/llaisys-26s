#include "op.hpp"
#include "cpu/swiglu_cpu.hpp"

namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_SHAPE(out->shape(), gate->shape(), up->shape());
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    if (out->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && gate->isContiguous() && up->isContiguous(), "SwiGLU: all tensors must be contiguous.");
    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    size_t seqlen = out->shape()[0];
    size_t intermediate_size = out->shape()[1];
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(), seqlen, intermediate_size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
