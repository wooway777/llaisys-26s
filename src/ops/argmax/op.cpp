#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/argmax_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/argmax_nvidia.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/argmax_corex.cuh"
#endif

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype()); // 最大值与输入同类型；下标是 i64
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64, "argmax: max_idx must be i64");
    ASSERT(vals->isContiguous() && max_val->isContiguous(), "argmax: must be contiguous");

    // always support cpu calculation
    if (max_idx->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(reinterpret_cast<int64_t *>(max_idx->data()), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
    }

    llaisys::core::context().setDevice(max_idx->deviceType(), max_idx->deviceId());

    switch (max_idx->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(reinterpret_cast<int64_t *>(max_idx->data()), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        auto stream = llaisys::core::context().runtime().stream();
        return nvidia::argmax(reinterpret_cast<int64_t *>(max_idx->data()), max_val->data(), vals->data(),
                              vals->dtype(), vals->numel(), stream);
    }
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::argmax(max_idx->data(), max_val->data(), vals->data(),
                             vals->dtype(), vals->numel());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
