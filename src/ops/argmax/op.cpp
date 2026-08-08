#include "op.hpp"
#include "cpu/argmax_cpu.hpp"

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    CHECK_SAME_DTYPE(max_idx->dtype(), LLAISYS_DTYPE_I64);
    if (max_idx->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (max_idx->shape()[0] != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (max_val->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (max_val->shape()[0] != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (vals->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    ASSERT(max_idx->isContiguous() && max_val->isContiguous() && vals->isContiguous(), "Argmax: all tensors must be contiguous.");

    llaisys::core::context().setDevice(vals->deviceType(), vals->deviceId());

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), vals->numel());
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
