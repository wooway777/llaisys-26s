#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <type_traits>
#include <vector>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
namespace {

template <typename T>
void linear_kernel(T *out,
                   const T *in,
                   const T *weight,
                   const T *bias,
                   size_t m,
                   size_t n,
                   size_t k) {
    if constexpr (std::is_same_v<T, float>) {
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                float acc = bias ? bias[j] : 0.0f;
                const float *in_row = in + i * k;
                const float *w_row = weight + j * k;
                for (size_t x = 0; x < k; x++) {
                    acc += in_row[x] * w_row[x];
                }
                out[i * n + j] = acc;
            }
        }
    } else {
        std::vector<float> in_f(m * k);
        std::vector<float> w_f(n * k);
        std::vector<float> b_f;
        for (size_t i = 0; i < in_f.size(); i++) {
            in_f[i] = utils::cast<float>(in[i]);
        }
        for (size_t i = 0; i < w_f.size(); i++) {
            w_f[i] = utils::cast<float>(weight[i]);
        }
        if (bias) {
            b_f.resize(n);
            for (size_t i = 0; i < n; i++) {
                b_f[i] = utils::cast<float>(bias[i]);
            }
        }
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                float acc = bias ? b_f[j] : 0.0f;
                const float *in_row = in_f.data() + i * k;
                const float *w_row = w_f.data() + j * k;
                for (size_t x = 0; x < k; x++) {
                    acc += in_row[x] * w_row[x];
                }
                out[i * n + j] = utils::cast<T>(acc);
            }
        }
    }
}

} // namespace

void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    if (bias) {
        CHECK_SAME_DEVICE(out, bias);
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }
    CHECK_ARGUMENT(out->ndim() == 2 && in->ndim() == 2 && weight->ndim() == 2, "linear expects 2D tensors");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous() && (!bias || bias->isContiguous()), "linear: tensors must be contiguous.");

    CHECK_ARGUMENT(in->shape()[1] == weight->shape()[1], "linear input width must match weight width");
    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0], "linear output rows must match input rows");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0], "linear output cols must match weight rows");
    if (bias) {
        CHECK_ARGUMENT(bias->ndim() == 1 && bias->shape()[0] == out->shape()[1], "linear bias must match output width");
    }

    const size_t m = in->shape()[0];
    const size_t n = weight->shape()[0];
    const size_t k = in->shape()[1];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        switch (out->dtype()) {
        case LLAISYS_DTYPE_F32:
            return linear_kernel(
                reinterpret_cast<float *>(out->data()),
                reinterpret_cast<const float *>(in->data()),
                reinterpret_cast<const float *>(weight->data()),
                bias ? reinterpret_cast<const float *>(bias->data()) : nullptr,
                m,
                n,
                k);
        case LLAISYS_DTYPE_F16:
            return linear_kernel(
                reinterpret_cast<fp16_t *>(out->data()),
                reinterpret_cast<const fp16_t *>(in->data()),
                reinterpret_cast<const fp16_t *>(weight->data()),
                bias ? reinterpret_cast<const fp16_t *>(bias->data()) : nullptr,
                m,
                n,
                k);
        case LLAISYS_DTYPE_BF16:
            return linear_kernel(
                reinterpret_cast<bf16_t *>(out->data()),
                reinterpret_cast<const bf16_t *>(in->data()),
                reinterpret_cast<const bf16_t *>(weight->data()),
                bias ? reinterpret_cast<const bf16_t *>(bias->data()) : nullptr,
                m,
                n,
                k);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
        }
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return linear(out, in, weight, bias);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out, in, weight, bias);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
