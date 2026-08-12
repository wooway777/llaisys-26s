#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"
#if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API)
#include "nvidia/rope_nvidia.hpp"
#endif

namespace llaisys::ops {

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_ARGUMENT(in->ndim() == 3 && out->ndim() == 3,
                    "RoPE input and output must be 3D");
    CHECK_ARGUMENT(pos_ids->ndim() == 1,
                    "RoPE position ids must be 1D");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64,
                    "RoPE position ids must have I64 dtype");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());

    CHECK_ARGUMENT(out->shape() == in->shape(),
                    "RoPE output shape must match input");
    CHECK_ARGUMENT(pos_ids->shape()[0] == in->shape()[0],
                    "RoPE position count must equal sequence length");
    CHECK_ARGUMENT(in->shape()[2] % 2 == 0,
                    "RoPE head dimension must be even");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE theta must be positive");

    ASSERT(out->isContiguous() && in->isContiguous() &&
                pos_ids->isContiguous(),
            "RoPE: all tensors must be contiguous.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(),
                         in->shape()[0], in->shape()[1], in->shape()[2], theta);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(),
                            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(),
                            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
