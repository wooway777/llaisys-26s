#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/rope_corex.cuh"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "rope: pos_ids must be i64");
    ASSERT(out->shape() == in->shape(), "rope: out shape == in shape");
    ASSERT(in->shape().size() == 3 && in->shape()[2] % 2 == 0, "rope: need 3D with even head_dim");
    ASSERT(pos_ids->shape()[0] == in->shape()[0], "rope: pos_ids length == seq_len");

    const size_t seq_len = in->shape()[0], nh = in->shape()[1], hd = in->shape()[2];

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), seq_len, nh, hd, theta);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), seq_len, nh, hd, theta);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        auto stream = llaisys::core::context().runtime().stream();
        return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), seq_len, nh, hd, theta, stream);
    }
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::rope(out->data(), in->data(), pos_ids->data(),
                           out->dtype(), seq_len, nh, hd, theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
