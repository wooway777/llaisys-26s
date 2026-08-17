#include "rope_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

#include <cmath>

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

// split-half layout: the first half of head_dim is the "a" component, the second
// half is "b"; RoPE rotates the (a, b) pair by the position-angle. One thread per
// frequency index writes both rotated halves.
template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            size_t sequence_length, size_t heads, size_t head_dim, float theta) {
    const size_t half_dim = head_dim / 2;
    const size_t total = sequence_length * heads * half_dim;
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const size_t seq = i / (heads * half_dim);
    const size_t rem = i % (heads * half_dim);
    const size_t head = rem / half_dim;
    const size_t idx = rem % half_dim;

    const float position = static_cast<float>(pos_ids[seq]);
    const size_t base = (seq * heads + head) * head_dim;

    const float first = llaisys::device::nvidia::to_float<T>(in[base + idx]);
    const float second = llaisys::device::nvidia::to_float<T>(in[base + half_dim + idx]);

    const float exponent = 2.0f * static_cast<float>(idx) / static_cast<float>(head_dim);
    const float angle = position / powf(theta, exponent);
    const float sine = sinf(angle);
    const float cosine = cosf(angle);

    out[base + idx] = llaisys::device::nvidia::from_float<T>(first * cosine - second * sine);
    out[base + half_dim + idx] =
        llaisys::device::nvidia::from_float<T>(second * cosine + first * sine);
}

template <typename T>
void launch_rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
                 size_t sequence_length, size_t heads, size_t head_dim, float theta) {
    const size_t half_dim = head_dim / 2;
    const size_t total = sequence_length * heads * half_dim;
    const size_t blocks = (total + kThreads - 1) / kThreads;
    rope_kernel<T><<<blocks, kThreads>>>(reinterpret_cast<T *>(out),
                                         reinterpret_cast<const T *>(in),
                                         reinterpret_cast<const int64_t *>(pos_ids),
                                         sequence_length, heads, head_dim, theta);
    llaisys::device::nvidia::check_cuda_launch("rope");
}
} // namespace

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, size_t sequence_length, size_t heads,
          size_t head_dim, float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_rope<float>(out, in, pos_ids, sequence_length, heads, head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return launch_rope<llaisys::bf16_t>(out, in, pos_ids, sequence_length, heads, head_dim, theta);
    case LLAISYS_DTYPE_F16:
        return launch_rope<llaisys::fp16_t>(out, in, pos_ids, sequence_length, heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
