#include "op.hpp"
#include "cpu/embedding_cpu.hpp"

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    CHECK_SAME_DTYPE(index->dtype(), LLAISYS_DTYPE_I64);
    if (out->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (weight->shape().size() != 2) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (index->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    if (out->shape()[1] != weight->shape()[1]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    switch (weight->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::embedding(out->data(), index->data(), weight->data(), weight->dtype(), out->shape()[1], out->strides()[0], index->shape()[0]);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
