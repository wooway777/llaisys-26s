#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());

    CHECK_ARGUMENT(vals->ndim() == 1, "Argmax currently requires a 1D input");
    CHECK_ARGUMENT(vals->numel() > 0, "Argmax input cannot be empty");
    CHECK_ARGUMENT(max_idx->numel() == 1, "Argmax index output must contain one element");
    CHECK_ARGUMENT(max_val->numel() == 1, "Argmax value output must contain one element");
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64, "Argmax index output must have int64 dtype");
    CHECK_ARGUMENT(
        max_idx->isContiguous() && max_val->isContiguous() && vals->isContiguous(),
        "Argmax tensors must be contiguous");

    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(
            reinterpret_cast<int64_t *>(max_idx->data()),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
    }

    core::context().setDevice(vals->deviceType(), vals->deviceId());

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(
            reinterpret_cast<int64_t *>(max_idx->data()),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
