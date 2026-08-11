#include "op.hpp"
#include "cpu/rms_norm_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (out->shape().size() != 2 || in->shape().size() != 2
        || weight->shape().size() != 1) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_SAME_SHAPE(in->shape(), out->shape());
    if (in->shape()[1] != weight->shape()[0]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(eps >= 0.0f, "RMS Norm: epsilon must be non-negative.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
                   "RMS Norm: all tensors must be contiguous.");

    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    switch (weight->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::rms_norm(out->data(), in->data(), weight->data(), eps,
                      weight->dtype(), in->shape()[0], in->shape()[1]);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::rmsNorm(out->data(), in->data(), weight->data(), eps,
                        weight->dtype(), in->shape()[0], in->shape()[1],
                        llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
