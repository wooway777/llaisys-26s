#include "op.hpp"
#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_DTYPE(pos_ids->dtype(), LLAISYS_DTYPE_I64);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    if (in->shape().size() != 3 || pos_ids->shape().size() != 1
        || in->shape()[0] != pos_ids->shape()[0]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
                   "RoPE: all tensors must be contiguous.");
    CHECK_ARGUMENT((out->shape()[2] & 1U) == 0, "RoPE: head dimension must be even.");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE: theta must be positive.");

    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::rope(out->data(), in->data(), pos_ids->data(), theta, in->dtype(),
                  in->shape()[0], in->shape()[1], in->shape()[2]);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::rope(out->data(), in->data(), pos_ids->data(), theta, in->dtype(),
                     in->shape()[0], in->shape()[1], in->shape()[2],
                     llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
