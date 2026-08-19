#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/rms_norm_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/rms_norm_metax.hpp"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "rms_norm: all tensors must be contiguous.");

    const auto &in_shape  = in->shape();
    const auto &out_shape = out->shape();
    const auto &w_shape   = weight->shape();

    ASSERT(in_shape.size() == 2, "rms_norm: input must be 2D.");
    ASSERT(out_shape.size() == 2, "rms_norm: output must be 2D.");
    ASSERT(w_shape.size() == 1, "rms_norm: weight must be 1D.");

    size_t batch = in_shape[0];
    size_t dim   = in_shape[1];
    ASSERT(out_shape[0] == batch && out_shape[1] == dim, "rms_norm: output shape must match input shape.");
    ASSERT(w_shape[0] == dim, "rms_norm: weight length must equal input feature dimension.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), eps, out->dtype(), batch, dim);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), eps, out->dtype(), batch, dim);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::rms_norm(out->data(), in->data(), weight->data(), eps, out->dtype(), batch, dim);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rms_norm(out->data(), in->data(), weight->data(), eps, out->dtype(), batch, dim);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
