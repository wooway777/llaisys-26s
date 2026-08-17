#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rms_norm_metax.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/rms_norm_corex.cuh"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_ARGUMENT(in->ndim() >= 1 && weight->ndim() == 1, "RMSNorm: input must have at least one dimension and weight must be 1D.");
    CHECK_ARGUMENT(weight->shape()[0] == in->shape().back(), "RMSNorm: weight size must match the last input dimension.");
    CHECK_ARGUMENT(eps >= 0.0f, "RMSNorm: eps must be non-negative.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
                   "RMSNorm: all tensors must be contiguous.");

    const size_t hidden_size = in->shape().back();
    CHECK_ARGUMENT(hidden_size > 0, "RMSNorm: the normalized dimension cannot be empty.");
    const size_t rows = in->numel() / hidden_size;
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                             rows, hidden_size, eps);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                                rows, hidden_size, eps, core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                               rows, hidden_size, eps, core::context().runtime().stream());
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), eps,
                               rows, hidden_size);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
