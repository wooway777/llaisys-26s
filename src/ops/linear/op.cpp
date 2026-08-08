#include "op.hpp"
#include "cpu/linear_cpu.hpp"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight, bias);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype(), bias->dtype());
    if (out->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (in->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (weight->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (bias->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (in->shape()[1] != weight->shape()[1]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (bias->shape()[0] != weight->shape()[0]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (in->shape()[0] != out->shape()[0]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (weight->shape()[0] != out->shape()[1]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "Linear: all tensors must be contiguous.");
    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    switch (weight->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::linear(out->data(), in->data(), weight->data(), bias->data(), weight->dtype(), in->shape()[0], in->shape()[1], out->shape()[1]);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
