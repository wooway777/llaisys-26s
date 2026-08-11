#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/argmax_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/argmax_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/argmax_metax.hpp"
#endif

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_val, max_idx, vals);

    ASSERT(vals->ndim() == 1, "Argmax: vals must be 1D tensor.");
    ASSERT(max_idx->numel() == 1 && max_val->numel() == 1, "Argmax: outputs must contain single element.");
    ASSERT(vals->isContiguous() && max_idx->isContiguous() && max_val->isContiguous(), "Argmax: all tensors must be contiguous.");
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64, "Argmax: max_idx must be int64.");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());

    // always support cpu calculation
    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(max_val->data(), max_idx->data(), vals->data(), vals->dtype(), vals->numel());
    }

    llaisys::core::context().setDevice(max_val->deviceType(), max_val->deviceId());

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(max_val->data(), max_idx->data(), vals->data(), vals->dtype(), vals->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::argmax(max_val->data(), max_idx->data(), vals->data(), vals->dtype(), vals->numel());
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::argmax(max_val->data(), max_idx->data(), vals->data(), vals->dtype(), vals->numel());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::argmax(max_val->data(), max_idx->data(), vals->data(), vals->dtype(), vals->numel());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
