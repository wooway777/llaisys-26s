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
void rms_norm_kernel(T *out, const T *in, const T *weight, size_t rows, size_t width, float eps) {
    for (size_t i = 0; i < rows; i++) {
        float mean = 0.0f;
        const T *in_row = in + i * width;
        for (size_t j = 0; j < width; j++) {
            float value = utils::cast<float>(in_row[j]);
            mean += value * value;
        }
        mean = mean / static_cast<float>(width) + eps;
        float inv = 1.0f / std::sqrt(mean);
        T *out_row = out + i * width;
        for (size_t j = 0; j < width; j++) {
            float value = utils::cast<float>(in_row[j]) * inv * utils::cast<float>(weight[j]);
            out_row[j] = utils::cast<T>(value);
        }
    }
}

} // namespace

void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_ARGUMENT(out->ndim() == 2 && in->ndim() == 2 && weight->ndim() == 1, "rms_norm expects 2D input/output and 1D weight");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "rms_norm: tensors must be contiguous.");
    CHECK_ARGUMENT(out->shape() == in->shape(), "rms_norm output shape must match input shape");
    CHECK_ARGUMENT(weight->shape()[0] == in->shape()[1], "rms_norm weight length must match input width");

    const size_t rows = in->shape()[0];
    const size_t width = in->shape()[1];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        switch (out->dtype()) {
        case LLAISYS_DTYPE_F32:
            return rms_norm_kernel(
                reinterpret_cast<float *>(out->data()),
                reinterpret_cast<const float *>(in->data()),
                reinterpret_cast<const float *>(weight->data()),
                rows,
                width,
                eps);
        case LLAISYS_DTYPE_F16:
            return rms_norm_kernel(
                reinterpret_cast<fp16_t *>(out->data()),
                reinterpret_cast<const fp16_t *>(in->data()),
                reinterpret_cast<const fp16_t *>(weight->data()),
                rows,
                width,
                eps);
        case LLAISYS_DTYPE_BF16:
            return rms_norm_kernel(
                reinterpret_cast<bf16_t *>(out->data()),
                reinterpret_cast<const bf16_t *>(in->data()),
                reinterpret_cast<const bf16_t *>(weight->data()),
                rows,
                width,
                eps);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
        }
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return rms_norm(out, in, weight, eps);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rms_norm(out, in, weight, eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
