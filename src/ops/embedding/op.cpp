#include "op.hpp"
#include "../../utils.hpp"
#include "cpu/embedding_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.hpp"
#endif
#include "../../core/llaisys_core.hpp"
namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(out->dtype() == weight->dtype(), "Embedding: out and weight must have the same dtype.");
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index must be of type int64.");
    CHECK_ARGUMENT(index->ndim() == 1, "Embedding: index must be a 1D tensor.");
    CHECK_ARGUMENT(weight->ndim() == 2, "Embedding: weight must be a 2D tensor.");
    CHECK_ARGUMENT(out->ndim() == 2, "Embedding: out must be a 2D tensor.");
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0], "Embedding: out and index must have the same number of rows.");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[1], "Embedding: out and weight must have the same number of columns.");
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(), "Embedding: all tensors must be contiguous.");
    if(weight->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), index->data(), weight->data(), weight->dtype(), index->numel(), weight->shape()[0], weight->shape()[1]);
    }
    llaisys::core::context().setDevice(weight->deviceType(), weight->deviceId());
    switch (weight->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::embedding(out->data(), index->data(), weight->data(), weight->dtype(), index->numel(), weight->shape()[0], weight->shape()[1]);
#ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::embedding(out->data(), index->data(), weight->data(), weight->dtype(), index->numel(), weight->shape()[0], weight->shape()[1]);
#endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
}
}
} // namespace llaisys::ops

