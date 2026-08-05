#include "rope_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cmath>
#include <cstdint>

__global__ void rope_kernel(void *out, const void *in, const int64_t *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    size_t half_dim = head_dim / 2;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seq_len * n_heads * half_dim;
    if (idx >= total) {
        return;
    }

    size_t j = idx % half_dim;
    size_t tmp = idx / half_dim;
    size_t head = tmp % n_heads;
    size_t seq = tmp / n_heads;
    size_t base = (seq * n_heads + head) * head_dim;

    double exponent = static_cast<double>(2 * j) / static_cast<double>(head_dim);
    double phi = static_cast<double>(pos_ids[seq]) / pow(static_cast<double>(theta), exponent);
    double sin_phi = sin(phi);
    double cos_phi = cos(phi);

    double a = static_cast<double>(llaisys::ops::moore::load_value(in, base + j, type));
    double b = static_cast<double>(llaisys::ops::moore::load_value(in, base + half_dim + j, type));

    llaisys::ops::moore::store_value(out, base + j, static_cast<float>(a * cos_phi - b * sin_phi), type);
    llaisys::ops::moore::store_value(out, base + half_dim + j, static_cast<float>(b * cos_phi + a * sin_phi), type);
}

namespace llaisys::ops::moore {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 256;
        size_t total = seq_len * n_heads * (head_dim / 2);
        int grid = static_cast<int>((total + block - 1) / block);
        rope_kernel<<<grid, block>>>(out, in, reinterpret_cast<const int64_t *>(pos_ids), type, seq_len, n_heads, head_dim, theta);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
