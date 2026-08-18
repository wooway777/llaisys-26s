#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.cuh"
#endif
#ifdef ENABLE_MACA_API
#include "maca/rms_norm_maca.cuh"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    ASSERT(out->ndim() == 2 && in->ndim() == 2, "RMS Norm: out and input must be 2D.");
    ASSERT(weight->ndim() == 1, "RMS Norm: weight must be 1D.");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    ASSERT(weight->shape()[0] == in->shape()[1], "RMS Norm: weight size must match the input row size.");
    ASSERT(in->shape()[0] > 0 && in->shape()[1] > 0, "RMS Norm: input dimensions must be non-zero.");
    ASSERT(eps > 0.0f, "RMS Norm: eps must be positive.");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "RMS Norm: all tensors must be contiguous.");

    const size_t num_rows = in->shape()[0];
    const size_t hidden_size = in->shape()[1];

    // Always support CPU calculation.
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), num_rows, hidden_size, eps);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), num_rows, hidden_size, eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), num_rows, hidden_size, eps);
#endif
#ifdef ENABLE_MACA_API
    case LLAISYS_DEVICE_MACA:
        return maca::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), num_rows, hidden_size, eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
