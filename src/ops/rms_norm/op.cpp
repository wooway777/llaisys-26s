#include "op.hpp"
#include "llaisys.h"
#include "../../core/llaisys_core.hpp"  
#include "../../utils.hpp"  
#include "cpu/rms_norm_cpu.hpp"    
namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    ASSERT(in->shape().size() >= 1, "rms_norm: input must be at least 1D");
    auto in_shape = in->shape();
    size_t D = in_shape.back();
    ASSERT(weight->shape().size() == 1 && weight->shape()[0] == D,
           "rms_norm: weight must be 1D with size equal to input last dim");
    ASSERT(out->shape() == in_shape, "rms_norm: output shape must match input shape");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "rms_norm: all tensors must be contiguous");
    size_t M = in->numel() / D;
    size_t K = D;
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(),
                             out->dtype(), M, K, eps);
    }
    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(out->data(), in->data(), weight->data(),
                             out->dtype(), M, K, eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED(); // 作业4再实现
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
