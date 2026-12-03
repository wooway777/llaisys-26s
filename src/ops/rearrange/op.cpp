#include "op.hpp"

#include "../cpu_helpers.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

#ifdef ENABLE_NVIDIA_API
#include "../nvidia/nvidia_ops.cuh"
#endif

namespace llaisys::ops {
void rearrange(tensor_t out, tensor_t in) {
    CHECK_SAME_DEVICE(out, in);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(out->isContiguous() && in->isContiguous(), "rearrange: tensors must be contiguous.");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        CHECK_ARGUMENT(in->ndim() >= 2, "rearrange expects at least 2 dimensions");
        std::vector<size_t> expected = in->shape();
        std::swap(expected[0], expected[1]);

        if (out->shape() == expected) {
            const size_t inner = std::accumulate(expected.begin() + 2, expected.end(), size_t(1), std::multiplies<size_t>());
            const size_t in_outer = in->shape()[1];
            const size_t out_outer = out->shape()[1];
            const size_t first = out->shape()[0];
            const size_t second = out->shape()[1];
            const size_t block = inner * out->elementSize();
            std::vector<std::byte> tmp(in->numel() * in->elementSize());
            std::memcpy(tmp.data(), in->data(), tmp.size());

            for (size_t i = 0; i < first; i++) {
                for (size_t j = 0; j < second; j++) {
                    size_t src_index = (j * in_outer + i) * inner;
                    size_t dst_index = (i * out_outer + j) * inner;
                    std::memcpy(out->data() + dst_index * out->elementSize(), tmp.data() + src_index * in->elementSize(), block);
                }
            }
            return;
        }

        CHECK_ARGUMENT(out->shape() == in->shape(), "rearrange output shape must match the input shape or its first-two-dim swap");
        std::memcpy(out->data(), in->data(), out->numel() * out->elementSize());
        return;
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return rearrange(out, in);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rearrange(out, in);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
