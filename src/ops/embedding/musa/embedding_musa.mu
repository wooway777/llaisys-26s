#include "embedding_musa.hpp"

#include "../../../utils.hpp"

#include <musa_runtime.h>
#include <musa_fp16.h>    // for __half
#include <musa_bf16.h>    // for __mt_bfloat16
#include <cstdint>

namespace llaisys::ops::musa {

template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight, size_t n, size_t d) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    size_t row = idx / d;
    size_t col = idx % d;
    int64_t tok = index[row];
    out[idx] = weight[tok * d + col];
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t n, size_t d) {
    if (n == 0 || d == 0) return;

    const int64_t *idx_ptr = reinterpret_cast<const int64_t*>(index);

    size_t total = n * d;
    int block = 256;
    int grid = (total + block - 1) / block;

    switch (type) {
        case LLAISYS_DTYPE_F32: {
            float *out_f = reinterpret_cast<float*>(out);
            const float *w_f = reinterpret_cast<const float*>(weight);
            embedding_kernel<<<grid, block>>>(out_f, idx_ptr, w_f, n, d);
            break;
        }
        case LLAISYS_DTYPE_F16: {
            __half *out_h = reinterpret_cast<__half*>(out);
            const __half *w_h = reinterpret_cast<const __half*>(weight);
            embedding_kernel<<<grid, block>>>(out_h, idx_ptr, w_h, n, d);
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            __mt_bfloat16 *out_bf = reinterpret_cast<__mt_bfloat16*>(out);
            const __mt_bfloat16 *w_bf = reinterpret_cast<const __mt_bfloat16*>(weight);
            embedding_kernel<<<grid, block>>>(out_bf, idx_ptr, w_bf, n, d);
            break;
        }
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::musa
