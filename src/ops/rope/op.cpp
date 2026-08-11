#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rope_metax.hpp"
#endif
#ifdef ENABLE_COREX_API
#include "corex/rope_corex.cuh"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(in->ndim() == 3, "RoPE: input and output must have shape [seq_len, num_heads, head_dim].");
    CHECK_ARGUMENT(pos_ids->ndim() == 1 && pos_ids->shape()[0] == in->shape()[0],
                   "RoPE: pos_ids must have shape [seq_len].");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids must have i64 dtype.");
    CHECK_ARGUMENT(in->shape()[2] > 0 && in->shape()[2] % 2 == 0, "RoPE: head_dim must be a positive even number.");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE: theta must be positive.");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
                   "RoPE: all tensors must be contiguous.");

    const size_t seq_len = in->shape()[0];
    const size_t n_heads = in->shape()[1];
    const size_t head_dim = in->shape()[2];
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), reinterpret_cast<const int64_t *>(pos_ids->data()),
                         out->dtype(), seq_len, n_heads, head_dim, theta);
    }

    core::context().setDevice(out->deviceType(), out->deviceId());
    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), seq_len,
                            n_heads, head_dim, theta, core::context().runtime().stream());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), seq_len,
                           n_heads, head_dim, theta, core::context().runtime().stream());
#endif
#ifdef ENABLE_COREX_API
    case LLAISYS_DEVICE_COREX:
        return corex::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), theta,
                           seq_len, n_heads, head_dim);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
