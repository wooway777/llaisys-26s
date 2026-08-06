#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/embedding_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/embedding_metax.hpp"
#endif


namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    ASSERT(weight->ndim() == 2, "Embedding: weight must be 2D.");
    ASSERT(weight->numel() > 0, "Embedding: weight must not be empty.");
    ASSERT(index->ndim() == 1, "Embedding: index must be 1D.");
    ASSERT(index->numel() > 0, "Embedding: index must not be empty.");
    ASSERT(out->ndim() == 2, "Embedding: out must be 2D.");
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64,
            "Embedding: index must be int64.");
    const std::vector<size_t> expected_shape{
        index->shape()[0],
        weight->shape()[1],
    };
    ASSERT(out->shape() == expected_shape, "Embedding: output shape mismatch.");
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
            "Embedding: all tensors must be contiguous.");
    
    if (weight->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(
            out->data(),
            index->data(),
            weight->data(),
            weight->dtype(),
            index->shape()[0],
            weight->shape()[1],
            weight->shape()[0]
        );
    }

    llaisys::core::context().setDevice(
        weight->deviceType(), weight->deviceId()
    );

    switch (weight->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        nvidia::embedding(
            out->data(),
            index->data(),
            weight->data(),
            weight->dtype(),
            index->shape()[0],
            weight->shape()[1],
            weight->shape()[0]);
        return;
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        metax::embedding(
            out->data(),
            index->data(),
            weight->data(),
            weight->dtype(),
            index->shape()[0],
            weight->shape()[1],
            weight->shape()[0]);
        return;
#endif

    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
