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

    CHECK_ARGUMENT(out->ndim() == 3, "RoPE: out must be a 3D tensor.");
    CHECK_ARGUMENT(in->ndim() == 3, "RoPE: in must be a 3D tensor.");
    CHECK_ARGUMENT(pos_ids->ndim() == 1, "RoPE: pos_ids must be a 1D tensor.");

    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids dtype must be int64.");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());

    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(pos_ids->shape()[0] == in->shape()[0], "RoPE: pos_ids length must match seq_len.");

    CHECK_ARGUMENT(in->shape()[2] % 2 == 0, "RoPE: head_dim must be even.");
    CHECK_ARGUMENT(in->shape()[2] > 0, "RoPE: head_dim must be greater than zero.");

    ASSERT(
        out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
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
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(
            out->data(),
            in->data(),
            pos_ids->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            in->shape()[2],
            theta);

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(
            out->data(),
            in->data(),
            pos_ids->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            in->shape()[2],
            theta,
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
case LLAISYS_DEVICE_METAX:
    return metax::rope(
        out->data(),
        in->data(),
        pos_ids->data(),
        out->dtype(),
        in->shape()[0],
        in->shape()[1],
        in->shape()[2],
        theta,
        llaisys::core::context().runtime().stream());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
