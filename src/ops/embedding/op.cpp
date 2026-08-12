#include "op.hpp"
#include "cpu/embedding_cpu.hpp"

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(
        index->dtype() == LLAISYS_DTYPE_I64,
        "embedding: index must be int64_t"
    );
    CHECK_ARGUMENT(
        weight->ndim() == 2 && index->ndim() == 1
        && out->ndim() == 2,
        "input tensors must have compatible shapes"
    );
    CHECK_ARGUMENT(
        out->isContiguous() && 
        weight->isContiguous() && 
        index->isContiguous(),
        "embedding: output tensor must be contiguous"
    );

    core::context().setDevice(
        out->deviceType(),
        out->deviceId()
    );

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(
            out->data(),
            index->data(),
            weight->data(),
            index->numel(),
            weight->shape()[0],
            weight->shape()[1],
            weight->elementSize()
        );
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
