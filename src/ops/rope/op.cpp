#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <cmath>
#include <vector>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
namespace {

template <typename T>
void rope_kernel(T *out, const T *in, const int64_t *pos_ids, size_t seq, size_t heads, size_t head_dim, float theta) {
    const size_t half = head_dim / 2;
    for (size_t s = 0; s < seq; s++) {
        double pos = static_cast<double>(pos_ids[s]);
        for (size_t j = 0; j < half; j++) {
            double angle = pos / std::pow(static_cast<double>(theta), static_cast<double>(2.0 * j / head_dim));
            float c = static_cast<float>(std::cos(angle));
            float sn = static_cast<float>(std::sin(angle));
            for (size_t h = 0; h < heads; h++) {
                size_t base = (s * heads + h) * head_dim;
                float a = utils::cast<float>(in[base + j]);
                float b = utils::cast<float>(in[base + half + j]);
                out[base + j] = utils::cast<T>(a * c - b * sn);
                out[base + half + j] = utils::cast<T>(b * c + a * sn);
            }
        }
    }
}

} // namespace

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "rope position ids must be int64");
    CHECK_ARGUMENT(out->ndim() == 3 && in->ndim() == 3 && pos_ids->ndim() == 1, "rope expects 3D tensors and 1D position ids");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "rope: tensors must be contiguous.");
    CHECK_ARGUMENT(out->shape() == in->shape(), "rope input and output shapes must match");
    CHECK_ARGUMENT(pos_ids->shape()[0] == in->shape()[0], "rope position ids length must match sequence length");
    CHECK_ARGUMENT(in->shape()[2] % 2 == 0, "rope head dimension must be even");
    CHECK_ARGUMENT(out->shape()[2] == in->shape()[2], "rope output dimension must match input dimension");

    const size_t seq = in->shape()[0];
    const size_t heads = in->shape()[1];
    const size_t head_dim = in->shape()[2];
    const int64_t *positions = reinterpret_cast<const int64_t *>(pos_ids->data());

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        switch (out->dtype()) {
        case LLAISYS_DTYPE_F32:
            return rope_kernel(
                reinterpret_cast<float *>(out->data()),
                reinterpret_cast<const float *>(in->data()),
                positions,
                seq,
                heads,
                head_dim,
                theta);
        case LLAISYS_DTYPE_F16:
            return rope_kernel(
                reinterpret_cast<fp16_t *>(out->data()),
                reinterpret_cast<const fp16_t *>(in->data()),
                positions,
                seq,
                heads,
                head_dim,
                theta);
        case LLAISYS_DTYPE_BF16:
            return rope_kernel(
                reinterpret_cast<bf16_t *>(out->data()),
                reinterpret_cast<const bf16_t *>(in->data()),
                positions,
                seq,
                heads,
                head_dim,
                theta);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
        }
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return rope(out, in, pos_ids, theta);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out, in, pos_ids, theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
