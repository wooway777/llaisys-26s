#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"
#include "nvidia/linear_nvidia.cuh"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
  const bool has_bias = bias != nullptr;
    if (has_bias) {
        CHECK_SAME_DEVICE(out, in, weight, bias);
        CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype(), bias->dtype());
    } else {
        CHECK_SAME_DEVICE(out, in, weight);
        CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    }

    CHECK_ARGUMENT(in->ndim() == 2, "linear: input must be a 2D tensor");
    CHECK_ARGUMENT(weight->ndim() == 2, "linear: weight must be a 2D tensor");
    const size_t m = in->shape()[0];
    const size_t k = in->shape()[1];
    const size_t n = weight->shape()[0];
    CHECK_ARGUMENT(weight->shape()[1] == k, "linear: weight shape must be [n, k] with k = in.shape[1]");
    CHECK_ARGUMENT(out->ndim() == 2 && out->shape()[0] == m && out->shape()[1] == n,
                   "linear: out shape must be [in.shape[0], weight.shape[0]]");
    if (has_bias) {
        CHECK_ARGUMENT(bias->ndim() == 1 && bias->shape()[0] == n, "linear: bias shape must be [weight.shape[0]]");
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous.");
    }
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "Linear: all tensors must be contiguous.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), has_bias ? bias->data() : nullptr,
                           out->dtype(), m, n, k, has_bias);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(), has_bias ? bias->data() : nullptr,
                              out->dtype(), m, n, k, has_bias);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
