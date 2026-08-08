#include "op.hpp"
#include "cpu/rope_cpu.hpp"

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_DTYPE(pos_ids->dtype(), LLAISYS_DTYPE_I64);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    if (in->shape().size() != 3 || pos_ids->shape().size() != 1 || in->shape()[0] != pos_ids->shape()[0]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "Rope: all tensors must be contiguous.");
    CHECK_ARGUMENT((out->shape()[2] & 1) == 0, "Rope: d must be even.");
    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::rope(out->data(), in->data(), pos_ids->data(), theta, in->dtype(), in->shape()[0], in->shape()[1], in->shape()[2]);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
