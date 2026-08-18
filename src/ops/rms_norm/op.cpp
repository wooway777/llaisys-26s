#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/rms_norm_corex.cuh"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->shape() == in->shape(), "rms_norm: out shape == in shape");
    ASSERT(weight->shape()[0] == in->shape().back(), "rms_norm: weight length must match last dim");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "rms_norm: must be contiguous");

    // 形状 (.., rows, cols)，按最后一维(每行)做归一化
    size_t rows = in->numel() / in->shape().back();
    size_t cols = in->shape().back();

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), rows, cols, eps);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), rows, cols, eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        auto stream = llaisys::core::context().runtime().stream();
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(), rows, cols, eps, stream);
    }
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::rms_norm(out->data(), in->data(), weight->data(),
                               out->dtype(), rows, cols, eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
