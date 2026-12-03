#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <cstring>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(index->ndim() == 1, "embedding index tensor must be 1D");
    CHECK_ARGUMENT(weight->ndim() == 2, "embedding weight tensor must be 2D");
    CHECK_ARGUMENT(out->ndim() == 2, "embedding output tensor must be 2D");
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64, "embedding index tensor must be int64");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(), "embedding: tensors must be contiguous.");
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0], "embedding output rows must match index length");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[1], "embedding output width must match weight width");
    CHECK_ARGUMENT(weight->shape()[0] > 0, "embedding weight must have at least one row");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        const size_t rows = index->shape()[0];
        const size_t width = weight->shape()[1];
        const size_t row_bytes = width * weight->elementSize();
        const int64_t *idx = reinterpret_cast<const int64_t *>(index->data());
        for (size_t i = 0; i < rows; i++) {
            CHECK_ARGUMENT(idx[i] >= 0 && static_cast<size_t>(idx[i]) < weight->shape()[0], "embedding index out of range");
            std::memcpy(
                out->data() + i * row_bytes,
                weight->data() + static_cast<size_t>(idx[i]) * row_bytes,
                row_bytes);
        }
        return;
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return embedding(out, index, weight);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(out, index, weight);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
