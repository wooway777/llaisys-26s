#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rope_metax.hpp"
#endif


namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_SHAPE(out->shape(), in->shape());

    ASSERT(out->ndim() == 3, "RoPE: out and input must be 3D.");
    ASSERT(pos_ids->ndim() == 1, "RoPE: position ids must be 1D.");
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64,
           "RoPE: position ids must be int64.");
    ASSERT(pos_ids->shape()[0] == in->shape()[0],
           "RoPE: position count must match sequence length.");
    ASSERT(in->shape()[2] > 0 && in->shape()[2] % 2 == 0,
           "RoPE: head dimension must be positive and even.");
    ASSERT(theta > 0.0f, "RoPE: theta must be positive.");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "RoPE: all tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(
            out->data(),
            in->data(),
            pos_ids->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            in->shape()[2],
            theta);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::rope(
            out->data(),
            in->data(),
            pos_ids->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            in->shape()[2],
            theta);
        return;
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        metax::rope(
            out->data(),
            in->data(),
            pos_ids->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            in->shape()[2],
            theta);
        return;
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
