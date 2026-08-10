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

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_ARGUMENT(in->ndim() == 2 && out->ndim() == 2 && weight->ndim() == 1,
                   "RmsNorm: input and output must be rank 2 and weight rank 1.");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1],
                   "RmsNorm: weight size must match the last input dimension.");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "RmsNorm: all tensors must be contiguous.");

    size_t M = in->shape()[0], N = in->shape()[1];

    if (in->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(out->data(), in->data(), weight->data(), eps, in->dtype(), M, N);
    }

    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());

    switch (in->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::rms_norm(out->data(), in->data(), weight->data(), eps, in->dtype(), M, N);
    #ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::rms_norm(out->data(), in->data(), weight->data(), eps,
                                    in->dtype(), M, N,
                                    llaisys::core::context().runtime().stream());
    #endif
    #ifdef ENABLE_METAX_API
        case LLAISYS_DEVICE_METAX:
            return metax::rms_norm(out->data(), in->data(), weight->data(), eps,
                                   in->dtype(), M, N,
                                   llaisys::core::context().runtime().stream());
    #endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
        }
}
} // namespace llaisys::ops
