#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {

void rope(
    tensor_t out,
    tensor_t in,
    tensor_t pos_ids,
    float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);

    CHECK_ARGUMENT(
        out->ndim() == 3 && in->ndim() == 3,
        "RoPE input and output must be 3D.");

    CHECK_ARGUMENT(
        pos_ids->ndim() == 1,
        "RoPE position IDs must be 1D.");

    CHECK_SAME_SHAPE(
        out->shape(),
        in->shape());

    CHECK_SAME_DTYPE(
        out->dtype(),
        in->dtype());

    CHECK_ARGUMENT(
        pos_ids->dtype() == LLAISYS_DTYPE_I64,
        "RoPE position IDs must have I64 dtype.");

    CHECK_ARGUMENT(
        pos_ids->shape()[0] == in->shape()[0],
        "RoPE position count must match sequence length.");

    CHECK_ARGUMENT(
        in->shape()[2] > 0
            && in->shape()[2] % 2 == 0,
        "RoPE head dimension must be a positive even number.");

    CHECK_ARGUMENT(
        theta > 0.0f,
        "RoPE theta must be positive.");

    CHECK_ARGUMENT(
        out->isContiguous()
            && in->isContiguous()
            && pos_ids->isContiguous(),
        "RoPE tensors must be contiguous.");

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

    core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(
            out->data(), in->data(), pos_ids->data(), out->dtype(),
            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rope(
            out->data(), in->data(), pos_ids->data(), out->dtype(),
            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
