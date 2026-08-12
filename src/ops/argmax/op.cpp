#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);

    CHECK_ARGUMENT(
        vals->ndim() == 1,
        "Argmax input must be a 1D tensor."
    );

    CHECK_ARGUMENT(
        vals->numel() > 0,
        "Argmax input must not be empty."
    );

    CHECK_ARGUMENT(
        max_idx->ndim() == 1
            && max_idx->numel() == 1,
        "Argmax index output must have shape [1]."
    );

    CHECK_ARGUMENT(
        max_val->ndim() == 1
            && max_val->numel() == 1,
        "Argmax value output must have shape [1]."
    );

    CHECK_ARGUMENT(
        max_idx->dtype() == LLAISYS_DTYPE_I64,
        "Argmax index output must have I64 dtype."
    );

    CHECK_SAME_DTYPE(
        max_val->dtype(),
        vals->dtype()
    );

    CHECK_ARGUMENT(
        max_idx->isContiguous()
            && max_val->isContiguous()
            && vals->isContiguous(),
        "Argmax tensors must be contiguous."
    );

    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(
            max_idx->data(),
            max_val->data(),
            vals->data(),
            vals->dtype(),
            vals->numel());
    }

    core::context().setDevice(vals->deviceType(), vals->deviceId());

#ifdef ENABLE_NVIDIA_API
    if (vals->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::argmax(
            max_idx->data(), max_val->data(), vals->data(), vals->dtype(), vals->numel());
    }
#endif
#ifdef ENABLE_METAX_API
    if (vals->deviceType() == LLAISYS_DEVICE_METAX) {
        return metax::argmax(
            max_idx->data(), max_val->data(), vals->data(), vals->dtype(), vals->numel());
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}

} // namespace llaisys::ops
