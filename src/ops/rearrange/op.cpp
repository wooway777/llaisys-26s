#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include <cstring>

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rearrange_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/rearrange_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/rearrange_metax.hpp"
#endif

namespace llaisys::ops {
void rearrange(tensor_t out, tensor_t in) {
    CHECK_SAME_DEVICE(out, in);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(out->isContiguous() && in->isContiguous(),
           "rearrange: both tensors must be contiguous.");
    ASSERT(out->numel() == in->numel(),
           "rearrange: total number of elements must match.");

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    const size_t numel = out->numel();
    const size_t elem_size = utils::dsize(out->dtype());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        std::memcpy(out->data(), in->data(), numel * elem_size);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rearrange(out->data(), in->data(), numel, elem_size);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::rearrange(out->data(), in->data(), numel, elem_size);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rearrange(out->data(), in->data(), numel, elem_size);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops