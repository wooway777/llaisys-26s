#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/add_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void add(tensor_t c, tensor_t a, tensor_t b) {
    CHECK_SAME_DEVICE(c, a, b);
    // Only support contiguous inputs with same shape for now.
    CHECK_SAME_SHAPE(c->shape(), a->shape(), b->shape());
    CHECK_SAME_DTYPE(c->dtype(), a->dtype(), b->dtype());
    CHECK_ARGUMENT(c->isContiguous() && a->isContiguous() && b->isContiguous(),
                   "Add: all tensors must be contiguous.");

    llaisys::core::context().setDevice(c->deviceType(), c->deviceId());
    switch (c->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::add(c->data(), a->data(), b->data(), c->dtype(), c->numel(),
                    llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
