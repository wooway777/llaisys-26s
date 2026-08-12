#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/linear_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/linear_corex.cuh"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(in->shape().size() == 2 && weight->shape().size() == 2, "linear: in and weight must be 2D");
    ASSERT(in->shape()[1] == weight->shape()[1], "linear: K mismatch");
    ASSERT(out->shape()[0] == in->shape()[0] && out->shape()[1] == weight->shape()[0], "linear: out shape mismatch");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "linear: must be contiguous");

    const std::byte *bias_data = nullptr;
    if (bias != nullptr && bias->numel() > 0) {
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
        bias_data = bias->data();
    }
    const size_t M = in->shape()[0], K = in->shape()[1], N = weight->shape()[0];

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), M, K, N);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), M, K, N);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        auto stream = llaisys::core::context().runtime().stream();
        return nvidia::linear(out->data(), in->data(), weight->data(), bias_data, out->dtype(), M, K, N, stream);
    }
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        // CoreX 签名是 (m, n, k)：n=输出维(weight 行数), k=输入维
        return corex::linear(out->data(), in->data(), weight->data(), bias_data,
                             out->dtype(), M, N, K);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
