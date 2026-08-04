#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.cuh"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    ASSERT(out->isContiguous(), "RoPE: out must be contiguous.");
    ASSERT(in->isContiguous(), "RoPE: in must be contiguous.");
    ASSERT(pos_ids->isContiguous(), "RoPE: pos_ids must be contiguous.");
    ASSERT(in->shape().size() == 3, "RoPE: in must be 3D [seqlen, nhead, d].");
    ASSERT(pos_ids->shape().size() == 1, "RoPE: pos_ids must be 1D [seqlen].");
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids must be Int64.");

    size_t seqlen = in->shape()[0];
    size_t nhead = in->shape()[1];
    size_t d = in->shape()[2];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ids->data(),
                        out->dtype(), pos_ids->dtype(), theta, seqlen, nhead, d);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(), in->data(), pos_ids->data(),
                        out->dtype(), pos_ids->dtype(), theta, seqlen, nhead, d);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), pos_ids->data(),
                           out->dtype(), pos_ids->dtype(), theta, seqlen, nhead, d);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
