#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.cuh"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/embedding_iluvatar.cuh"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    // 所有张量必须位于相同设备。
    CHECK_SAME_DEVICE(out, index, weight);

    // index为一维，weight和out为二维。
    CHECK_ARGUMENT(
        index->ndim() == 1,
        "Embedding: index must be a 1D tensor.");
    CHECK_ARGUMENT(
        weight->ndim() == 2,
        "Embedding: weight must be a 2D tensor.");
    CHECK_ARGUMENT(
        out->ndim() == 2,
        "Embedding: out must be a 2D tensor.");

    // PyTorch的embedding索引使用Int64。
    CHECK_ARGUMENT(
        index->dtype() == LLAISYS_DTYPE_I64,
        "Embedding: index must use Int64.");

    // 输出类型必须与权重类型相同。
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    // 输出形状应为 [索引数量, embedding维度]。
    CHECK_ARGUMENT(
        out->shape()[0] == index->shape()[0]
            && out->shape()[1] == weight->shape()[1],
        "Embedding: output shape is invalid.");

    ASSERT(
        out->isContiguous()
            && index->isContiguous()
            && weight->isContiguous(),
        "Embedding: all tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(
            out->data(),
            index->data(),
            weight->data(),
            index->numel(),
            weight->shape()[0],
            weight->shape()[1],
            weight->elementSize());
    }

    llaisys::core::context().setDevice(
        out->deviceType(),
        out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(
            out->data(),
            index->data(),
            weight->data(),
            index->numel(),
            weight->shape()[0],
            weight->shape()[1],
            weight->elementSize());

#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(
        out->data(),
        index->data(),
        weight->data(),
        index->numel(),
        weight->shape()[0],
        weight->shape()[1],
        weight->elementSize());
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::embedding(
            out->data(),
            index->data(),
            weight->data(),
            index->numel(),
            weight->shape()[0],
            weight->shape()[1],
            weight->elementSize());
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
