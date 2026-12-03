#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in ,weight);
    CHECK_ARGUMENT(out->ndim() == 2, "RMSNorm: out must be a 2D tensor.");
    CHECK_ARGUMENT(in->ndim() == 2, "RMSNorm: in must be a 2D tensor.");
    CHECK_ARGUMENT(weight->ndim() == 1, "RMSNorm: weight must be a 1D tensor.");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    CHECK_ARGUMENT(eps >= 0, "RMSNorm: eps must be greater than 0.");
    size_t row = in->shape()[0];
    size_t col = in->shape()[1];
    CHECK_ARGUMENT(weight->shape()[0] == col, "RMSNorm: weight's size must match in's second dimension.");
    CHECK_ARGUMENT(out->shape()[0] == row && out->shape()[1] == col, "RMSNorm: output shape must be [row, col].");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "RMSNorm: all tensors must be contiguous.");
    if(in->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), row, col, eps);
    }
    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), row, col, eps);
#ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), row, col, eps);
#endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
}
} 
}// namespace llaisys::ops

