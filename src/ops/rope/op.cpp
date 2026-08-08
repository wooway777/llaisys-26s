#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_cuda.hpp"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    ASSERT(out->dtype() == in->dtype(), "rope: out and in must have the same dtype");
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "rope: pos_ids must be int64");
    ASSERT(in->ndim() == 3 && out->ndim() == 3 && pos_ids->ndim() == 1,
           "rope: expected 3D input/output and 1D positions");
    ASSERT(out->shape() == in->shape() && pos_ids->shape()[0] == in->shape()[0],
           "rope: invalid shapes");
    ASSERT(in->shape()[2] % 2 == 0, "rope: head dimension must be even");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "rope: all tensors must be contiguous");
    ASSERT(theta > 0.0f, "rope: theta must be positive");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(),
                         in->shape()[0], in->shape()[1], in->shape()[2], theta);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
#ifdef ENABLE_NVIDIA_API
    if (out->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(),
                            in->shape()[0], in->shape()[1], in->shape()[2], theta);
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
