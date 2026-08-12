#include "embedding_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

namespace {
template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight, size_t nindex,
                                 size_t vocab_size, size_t hidden_size) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t numel = nindex * hidden_size;
    if (i >= numel) return;
    const size_t output_row = i / hidden_size;
    const int64_t weight_row = index[output_row];
    if (weight_row >= 0 && static_cast<size_t>(weight_row) < vocab_size)
        out[i] = weight[static_cast<size_t>(weight_row) * hidden_size + i % hidden_size];
}

template <typename T>
void launch(T *out, const int64_t *index, const T *weight, size_t nindex, size_t vocab_size, size_t hidden_size) {
    constexpr int threads = 256;
    embedding_kernel<<<llaisys::ops::nvidia::detail::blocks_for(nindex * hidden_size, threads), threads>>>(
        out, index, weight, nindex, vocab_size, hidden_size);
}
} // namespace

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t dtype,
               size_t nindex, size_t vocab_size, size_t hidden_size) {
    const auto *indices = reinterpret_cast<const int64_t *>(index);
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(reinterpret_cast<float *>(out), indices, reinterpret_cast<const float *>(weight), nindex, vocab_size, hidden_size); break;
    case LLAISYS_DTYPE_F16: launch(reinterpret_cast<__half *>(out), indices, reinterpret_cast<const __half *>(weight), nindex, vocab_size, hidden_size); break;
    case LLAISYS_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(out), indices, reinterpret_cast<const __nv_bfloat16 *>(weight), nindex, vocab_size, hidden_size); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("embedding kernel launch");
}
} // namespace llaisys::ops::nvidia
