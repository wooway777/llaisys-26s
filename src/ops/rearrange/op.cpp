#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rearrange_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rearrange_metax.hpp"
#endif

namespace llaisys::ops {
void rearrange(tensor_t out, tensor_t in) {
    CHECK_SAME_DEVICE(out, in);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(out->shape() == in->shape(), "Rearrange: shapes must match.");
    CHECK_ARGUMENT(out->ndim() == in->ndim(), "Rearrange: ranks must match.");
    for (size_t i = 0; i < out->ndim(); ++i) {
        CHECK_ARGUMENT(out->strides()[i] >= 0 && in->strides()[i] >= 0,
                       "Rearrange: negative strides are not supported.");
    }

    if (out->data() == in->data()) {
        CHECK_ARGUMENT(out->strides() == in->strides(),
                       "Rearrange: overlapping in-place layout conversion is not supported.");
        return;
    }

    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        TO_BE_IMPLEMENTED();
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rearrange(
            out->data(), in->data(), in->shape().data(), out->strides().data(),
            in->strides().data(), in->ndim(), in->elementSize(), in->numel(),
            llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rearrange(
            out->data(), in->data(), in->shape().data(), out->strides().data(),
            in->strides().data(), in->ndim(), in->elementSize(), in->numel(),
            llaisys::core::context().runtime().stream());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
