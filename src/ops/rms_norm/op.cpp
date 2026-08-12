#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rms_norm_nvidia.hpp"
#endif

// ============ RMSNorm 算子入口（设备无关） ============
// RMSNorm 沿输入的最后一维（每一行）计算平方均值，不减去均值：
//
//   rms_scale = 1 / sqrt(mean(x[j]^2) + eps)
//   out[row, col] = x[row, col] * rms_scale * weight[col]
namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "rms_norm: all tensors must be contiguous.");

    CHECK_ARGUMENT(out->ndim() == 2, "rms_norm: out must be 2-D.");
    CHECK_ARGUMENT(in->ndim() == 2, "rms_norm: in must be 2-D.");
    CHECK_ARGUMENT(weight->ndim() == 1, "rms_norm: weight must be 1-D.");

    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1],
                   "rms_norm: weight length must equal input columns.");

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                             out->shape()[0], out->shape()[1], eps);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out->data(), in->data(), weight->data(), out->dtype(),
                                out->shape()[0], out->shape()[1], eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
