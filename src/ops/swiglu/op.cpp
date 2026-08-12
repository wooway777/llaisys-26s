#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <cmath>
#include <type_traits>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
namespace {

template <typename T>
void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    for (size_t i = 0; i < numel; i++) {
        float g = utils::cast<float>(gate[i]);
        float u = utils::cast<float>(up[i]);
        float value = u * (g / (1.0f + std::exp(-g)));
        out[i] = utils::cast<T>(value);
    }
}

} // namespace

void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    CHECK_ARGUMENT(out->shape() == gate->shape() && out->shape() == up->shape(), "swiglu tensors must have identical shapes");
    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(), "swiglu: tensors must be contiguous.");
    CHECK_ARGUMENT(out->ndim() == 2, "swiglu expects 2D tensors");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        switch (out->dtype()) {
        case LLAISYS_DTYPE_F32:
            return swiglu_kernel(
                reinterpret_cast<float *>(out->data()),
                reinterpret_cast<const float *>(gate->data()),
                reinterpret_cast<const float *>(up->data()),
                out->numel());
        case LLAISYS_DTYPE_F16:
            return swiglu_kernel(
                reinterpret_cast<fp16_t *>(out->data()),
                reinterpret_cast<const fp16_t *>(gate->data()),
                reinterpret_cast<const fp16_t *>(up->data()),
                out->numel());
        case LLAISYS_DTYPE_BF16:
            return swiglu_kernel(
                reinterpret_cast<bf16_t *>(out->data()),
                reinterpret_cast<const bf16_t *>(gate->data()),
                reinterpret_cast<const bf16_t *>(up->data()),
                out->numel());
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
        }
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return swiglu(out, gate, up);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::swiglu(out, gate, up);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
