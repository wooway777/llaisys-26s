#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/embedding_metax.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/embedding_corex.cuh"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(index->ndim() == 1, "Embedding: index must be 1D.");
    CHECK_ARGUMENT(weight->ndim() == 2 && out->ndim() == 2, "Embedding: weight and out must be 2D.");
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index must have i64 dtype.");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0] && out->shape()[1] == weight->shape()[1],
                   "Embedding: output shape must be [index_size, hidden_size].");
    CHECK_ARGUMENT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
                   "Embedding: all tensors must be contiguous.");
    CHECK_ARGUMENT(weight->dtype() == LLAISYS_DTYPE_F32 || weight->dtype() == LLAISYS_DTYPE_F16
                       || weight->dtype() == LLAISYS_DTYPE_BF16,
                   "Embedding: only f32, f16 and bf16 weights are supported.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), reinterpret_cast<const int64_t *>(index->data()), weight->data(),
                              index->numel(), weight->shape()[0], weight->shape()[1], weight->elementSize());
    }

    core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(out->data(), index->data(), weight->data(), out->dtype(),
                                 index->numel(), weight->shape()[0], weight->shape()[1],
                                 core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::embedding(out->data(), index->data(), weight->data(), out->dtype(),
                                index->numel(), weight->shape()[0], weight->shape()[1],
                                core::context().runtime().stream());
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::embedding(out->data(), index->data(), weight->data(), index->numel(),
                                weight->shape()[0], weight->shape()[1], weight->elementSize());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
