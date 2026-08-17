#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.cuh"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    ASSERT(out->isContiguous(), "Embedding: out must be contiguous.");
    ASSERT(index->isContiguous(), "Embedding: index must be contiguous.");
    ASSERT(weight->isContiguous(), "Embedding: weight must be contiguous.");
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index must be Int64.");
    ASSERT(out->shape().size() == 2, "Embedding: out must be 2D.");
    ASSERT(weight->shape().size() == 2, "Embedding: weight must be 2D.");

    size_t idx_len = index->shape()[0];
    size_t weight_cols = weight->shape()[1];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), index->data(), weight->data(),
                             index->dtype(), weight->dtype(), idx_len, weight_cols);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(out->data(), index->data(), weight->data(),
                             index->dtype(), weight->dtype(), idx_len, weight_cols);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(out->data(), index->data(), weight->data(),
                                index->dtype(), weight->dtype(), idx_len, weight_cols);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
