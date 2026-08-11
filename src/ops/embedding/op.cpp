#include "op.hpp"
#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    CHECK_SAME_DTYPE(index->dtype(), LLAISYS_DTYPE_I64);
    if (out->shape().size() != 2 || weight->shape().size() != 2
        || index->shape().size() != 1
        || out->shape()[0] != index->shape()[0]
        || out->shape()[1] != weight->shape()[1]) {
        EXCEPTION_SHAPE_MISMATCH;
    }
    CHECK_ARGUMENT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
                   "Embedding: all tensors must be contiguous.");

    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    switch (weight->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        cpu::embedding(out->data(), index->data(), weight->data(), weight->dtype(),
                       out->shape()[1], out->strides()[0], index->shape()[0]);
        return;
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::embedding(out->data(), index->data(), weight->data(), weight->dtype(),
                          index->shape()[0], weight->shape()[1], weight->shape()[0],
                          llaisys::core::context().runtime().stream());
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
