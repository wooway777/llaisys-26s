#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "../metax/metax_ops.hpp"
#endif

namespace llaisys::ops {

void rms_norm(
    tensor_t out,
    tensor_t in,
    tensor_t weight,
    float eps) {
    CHECK_SAME_DEVICE(out, in, weight);

    CHECK_ARGUMENT(
        out->ndim() == 2 && in->ndim() == 2,
        "RMSNorm input and output must be 2D.");

    CHECK_ARGUMENT(
        weight->ndim() == 1,
        "RMSNorm weight must be 1D.");

    CHECK_SAME_SHAPE(
        out->shape(),
        in->shape());

    CHECK_ARGUMENT(
        weight->shape()[0] == in->shape()[1],
        "RMSNorm weight size must match hidden size.");

    CHECK_SAME_DTYPE(
        out->dtype(),
        in->dtype(),
        weight->dtype());

    CHECK_ARGUMENT(
        out->isContiguous()
            && in->isContiguous()
            && weight->isContiguous(),
        "RMSNorm tensors must be contiguous.");

    CHECK_ARGUMENT(
        eps > 0.0f,
        "RMSNorm epsilon must be positive.");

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

    core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(
            out->data(), in->data(), weight->data(), out->dtype(),
            in->shape()[0], in->shape()[1], eps);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rms_norm(
            out->data(), in->data(), weight->data(), out->dtype(),
            in->shape()[0], in->shape()[1], eps);
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
