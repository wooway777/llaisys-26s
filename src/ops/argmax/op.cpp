#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/argmax_nvidia.hpp"
#endif

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    ASSERT(vals->isContiguous(), "vals must be contiguous");

    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        cpu::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), max_idx->dtype(), vals->numel());
        return;
    }

    llaisys::core::context().setDevice(vals->deviceType(), vals->deviceId());
    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), max_idx->dtype(), vals->numel());
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), max_idx->dtype(),
                       vals->numel());
        break;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
    return;
}
} // namespace llaisys::ops
