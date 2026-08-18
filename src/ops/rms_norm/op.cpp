#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API)
#include "nvidia/rms_norm_nvidia.hpp"
#endif

namespace llaisys::ops {

void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_ARGUMENT(in->ndim() == 2 && out->ndim() == 2,
                    "rms_norm input and output must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 1,
                    "rms_norm weight must be 1D");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    CHECK_ARGUMENT(out->shape() == in->shape(),
                    "rms_norm output shape must match input");
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1],
                    "rms_norm weight length mismatch");
    CHECK_ARGUMENT(eps >= 0.0f, "rms_norm eps must be non-negative");

    ASSERT(out->isContiguous() && in->isContiguous() &&
                weight->isContiguous(),
            "RmsNorm: all tensors must be contiguous.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                             in->shape()[0], in->shape()[1], eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                                in->shape()[0], in->shape()[1], eps);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                                in->shape()[0], in->shape()[1], eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
