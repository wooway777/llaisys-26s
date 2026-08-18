#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.cuh"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/rms_norm_iluvatar.cuh"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(
        out->dtype(),
        in->dtype(),
        weight->dtype());
    CHECK_SAME_SHAPE(out->shape(), in->shape());

    // 当前版本处理二维输入，并沿最后一维标准化。
    CHECK_ARGUMENT(
        in->ndim() == 2,
        "RMSNorm: input must be a 2D tensor.");
    CHECK_ARGUMENT(
        weight->ndim() == 1,
        "RMSNorm: weight must be a 1D tensor.");
    CHECK_ARGUMENT(
        in->shape()[1] > 0,
        "RMSNorm: feature dimension must not be empty.");
    CHECK_ARGUMENT(
        weight->shape()[0] == in->shape()[1],
        "RMSNorm: weight shape is invalid.");
    CHECK_ARGUMENT(
        eps >= 0.0f,
        "RMSNorm: eps must not be negative.");

    ASSERT(
        out->isContiguous()
            && in->isContiguous()
            && weight->isContiguous(),
        "RMSNorm: all tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);
    }

    llaisys::core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps);

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps,
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            eps,
            llaisys::core::context().runtime().stream());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
