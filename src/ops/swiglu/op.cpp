#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/swiglu_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/swiglu_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/swiglu_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/swiglu_metax.hpp"
#endif

namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
   CHECK_SAME_DEVICE(out, gate, up);

    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());

    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(),
           "swiglu: all tensors must be contiguous.");

    const auto &out_shape  = out->shape();
    const auto &gate_shape = gate->shape();
    const auto &up_shape   = up->shape();

    ASSERT(out_shape.size() == 2, "swiglu: out must be 2D (seqlen, intermediate_size).");
    ASSERT(gate_shape.size() == 2, "swiglu: gate must be 2D.");
    ASSERT(up_shape.size() == 2, "swiglu: up must be 2D.");

    ASSERT(out_shape == gate_shape && out_shape == up_shape,
           "swiglu: all tensors must have the same shape.");

    size_t numel = out->numel();

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        break;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
