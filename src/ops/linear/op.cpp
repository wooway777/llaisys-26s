#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/linear_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/linear_metax.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
   if (bias) {
        CHECK_SAME_DEVICE(out, in, weight, bias);
    } else {
        CHECK_SAME_DEVICE(out, in, weight);
    }

    if (bias) {
        CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype(), bias->dtype());
    } else {
        CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    }

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "linear: all tensors must be contiguous.");
    if (bias) {
        ASSERT(bias->isContiguous(), "linear: bias must be contiguous.");
    }

    const auto &in_shape  = in->shape();
    const auto &w_shape   = weight->shape();
    const auto &out_shape = out->shape();

    ASSERT(in_shape.size() == 2, "linear: input must be 2D.");
    ASSERT(w_shape.size() == 2, "linear: weight must be 2D.");
    ASSERT(out_shape.size() == 2, "linear: output must be 2D.");

    size_t batch = in_shape[0];
    size_t in_feature = in_shape[1];
    size_t out_feature = w_shape[0];

    ASSERT(w_shape[1] == in_feature, "linear: weight shape mismatch: (out_feature, in_feature) expected.");
    ASSERT(out_shape[0] == batch && out_shape[1] == out_feature,
           "linear: output shape must be (batch, out_feature).");

    if (bias) {
        const auto &b_shape = bias->shape();
        ASSERT(b_shape.size() == 1 && b_shape[0] == out_feature,
               "linear: bias must be 1D with size out_feature.");
    }

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(),
                           bias ? bias->data() : nullptr,
                           out->dtype(), batch, in_feature, out_feature);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), batch, in_feature, out_feature);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), batch, in_feature, out_feature);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), batch, in_feature, out_feature);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
