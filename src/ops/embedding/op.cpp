#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_cuda.hpp"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "embedding: index must be int64");
    ASSERT(out->dtype() == weight->dtype(), "embedding: out and weight must have same dtype");
    ASSERT(index->ndim() == 1 && weight->ndim() == 2 && out->ndim() == 2,
           "embedding: expected index 1D, weight 2D and out 2D");
    ASSERT(out->shape()[0] == index->shape()[0] && out->shape()[1] == weight->shape()[1],
           "embedding: invalid output shape");
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "embedding: all tensors must be contiguous");

    switch (weight->dtype()) {
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_BF16:
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(weight->dtype());
    }

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), index->data(), weight->data(),
                              index->numel(), weight->shape()[0], weight->shape()[1],
                              weight->elementSize());
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
#ifdef ENABLE_NVIDIA_API
    if (out->deviceType() == LLAISYS_DEVICE_NVIDIA) {
        return nvidia::embedding(out->data(), index->data(), weight->data(),
                                 index->numel(), weight->shape()[0], weight->shape()[1],
                                 weight->elementSize());
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
