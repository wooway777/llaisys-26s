#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <limits>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
namespace {

void argmax_cpu_impl(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t dtype, size_t n) {
    float best_val = read_float(vals, dtype, 0);
    int64_t best_idx = 0;
    for (size_t i = 1; i < n; i++) {
        float cur = read_float(vals, dtype, i);
        if (cur > best_val) {
            best_val = cur;
            best_idx = static_cast<int64_t>(i);
        }
    }

    write_i64(max_idx, 0, best_idx);
    write_float(max_val, dtype, 0, best_val);
}

} // namespace

void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_ARGUMENT(vals->ndim() == 1, "argmax currently expects a 1D tensor");
    CHECK_ARGUMENT(max_idx->numel() == 1 && max_val->numel() == 1, "argmax outputs must contain a single element");
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64, "argmax index tensor must be int64");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    ASSERT(max_idx->isContiguous() && max_val->isContiguous() && vals->isContiguous(), "argmax: tensors must be contiguous.");

    const size_t n = vals->numel();
    CHECK_ARGUMENT(n > 0, "argmax requires a non-empty tensor");

    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return argmax_cpu_impl(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), n);
    }

    llaisys::core::context().setDevice(vals->deviceType(), vals->deviceId());
    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return argmax_cpu_impl(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), n);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::argmax(max_idx, max_val, vals);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
