#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/linear_cpu.hpp"
#include "llaisys.h"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight, bias);
    ASSERT(in->shape().size() >= 2, "linear: input must be at least 2D");
    ASSERT(weight->shape().size() == 2, "linear: weight must be 2D [out_features, in_features]");

    auto in_shape = in->shape();
    auto wt_shape = weight->shape();
    ASSERT(in_shape.back() == wt_shape[1], "linear: input last dim must equal weight in_features");
    ASSERT(bias->shape().size() == 1 && bias->shape()[0] == wt_shape[0], "linear: bias must be 1D with size out_features");

    auto expected_out_shape = in_shape;
    expected_out_shape.back() = wt_shape[0];
    ASSERT(out->shape() == expected_out_shape, "linear: output shape mismatch");

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_SAME_DTYPE(bias->dtype(), out->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous() && bias->isContiguous(),
           "linear: all tensors must be contiguous");

    size_t M = in->numel() / wt_shape[1];
    size_t K = wt_shape[1];
    size_t N = wt_shape[0];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias->data(),
                           out->dtype(), M, K, N);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), bias->data(),
                           out->dtype(), M, K, N);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops