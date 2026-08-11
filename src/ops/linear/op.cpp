#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.cuh"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/linear_iluvatar.cuh"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);

    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
    }

    // input、weight 和 out 都应为二维连续张量。
    CHECK_ARGUMENT(
        in->ndim() == 2,
        "Linear: input must be a 2D tensor.");
    CHECK_ARGUMENT(
        weight->ndim() == 2,
        "Linear: weight must be a 2D tensor.");
    CHECK_ARGUMENT(
        out->ndim() == 2,
        "Linear: out must be a 2D tensor.");

    CHECK_SAME_DTYPE(
        out->dtype(),
        in->dtype(),
        weight->dtype());

    if (bias != nullptr) {
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());

        CHECK_ARGUMENT(
            bias->ndim() == 1
                && bias->shape()[0] == weight->shape()[0],
            "Linear: bias shape is invalid.");
    }

    // input 的列数必须等于 weight 的列数。
    CHECK_ARGUMENT(
        in->shape()[1] == weight->shape()[1],
        "Linear: input and weight shapes are incompatible.");

    // 输出形状为 [input 行数, weight 行数]。
    CHECK_ARGUMENT(
        out->shape()[0] == in->shape()[0]
            && out->shape()[1] == weight->shape()[0],
        "Linear: output shape is invalid.");

    ASSERT(
        out->isContiguous()
            && in->isContiguous()
            && weight->isContiguous()
            && (bias == nullptr || bias->isContiguous()),
        "Linear: all tensors must be contiguous.");

    const std::byte *bias_data =
        bias == nullptr ? nullptr : bias->data();

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0]);
    }

    llaisys::core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0]);

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(
        out->data(),
        in->data(),
        weight->data(),
        bias_data,
        out->dtype(),
        in->shape()[0],
        in->shape()[1],
        weight->shape()[0],
        llaisys::core::context().runtime().stream());
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias_data,
            out->dtype(),
            in->shape()[0],
            in->shape()[1],
            weight->shape()[0],
            llaisys::core::context().runtime().stream());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
