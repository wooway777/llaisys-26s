#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in ,weight);
    CHECK_ARGUMENT(out->ndim() == 2, "Linear: out must be a 2D tensor.");
    CHECK_ARGUMENT(in->ndim() == 2, "Linear: in must be a 2D tensor.");
    CHECK_ARGUMENT(weight->ndim() == 2, "Linear: weight must be a 2D tensor.");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    size_t M = in->shape()[0];
    size_t K = in->shape()[1];
    size_t N = weight->shape()[0];
    CHECK_ARGUMENT(weight->shape()[1] == K, "Linear: weight's second dimension must match in's second dimension.");
    CHECK_ARGUMENT(out->shape()[0] == M && out->shape()[1] == N, "Linear: output shape must be [M, N].");
    if(bias)
    {
        CHECK_ARGUMENT(bias->ndim() == 1 && bias->shape()[0] == N, "Linear: bias must be a 1D tensor with size equal to weight's first dimension.");
        CHECK_SAME_DTYPE(bias->dtype(), out->dtype());
        CHECK_SAME_DEVICE(bias, out);
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous.");
    }
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "Linear: all tensors must be contiguous.");
    if(in->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), M, N, K);
    }
    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), M, N, K);
            #ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::linear(out->data(), in->data(), weight->data(), bias ? bias->data() : nullptr, out->dtype(), M, N, K);
            #endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
}
} }// namespace llaisys::ops

