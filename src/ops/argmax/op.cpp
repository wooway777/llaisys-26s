#include "op.hpp"
#include "llaisys.h"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/argmax_cpu.hpp"

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    fprintf(stderr, "[DEBUG] llaisys::ops::argmax called!\n");
    CHECK_SAME_DEVICE(max_idx, max_val, vals);

    ASSERT(vals->numel() > 0, "argmax: input tensor must not be empty.");
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64,
           "argmax: max_idx must be int64 type.");
    ASSERT(max_idx->numel() == 1 && max_val->numel() == 1,
           "argmax: output tensors must have exactly one element.");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    ASSERT(max_idx->isContiguous() && max_val->isContiguous() && vals->isContiguous(), "argmax: all tensors must be contiguous.");
    if (max_idx->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
    }

    // 否则设置设备上下文，然后按设备类型分派
    llaisys::core::context().setDevice(max_idx->deviceType(), max_idx->deviceId());
    switch (max_idx->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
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
