#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/argmax_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/argmax_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/argmax_metax.hpp"
#endif


namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);

    ASSERT(vals->ndim() == 1, "Argmax: vals must be 1D.");
    ASSERT(vals->numel() > 0, "Argmax: vals must not be empty.");
    ASSERT(max_idx->numel() == 1, "Argmax: max_idx must contain one element.");
    ASSERT(max_val->numel() == 1, "Argmax: max_val must contain one element.");
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64,
            "Argmax: max_idx must be int64.");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());

    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(
            max_idx->data(),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
    }

    llaisys::core::context().setDevice(
        vals->deviceType(), vals->deviceId());

    switch (vals->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::argmax(
            max_idx->data(),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
        return;
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        metax::argmax(
            max_idx->data(),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
        return;
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
