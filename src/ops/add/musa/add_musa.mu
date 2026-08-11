#include "add_musa.hpp"
#include "../../../utils.hpp"

#include <musa_runtime.h>
#include <musa_fp16.h>    // for __half (if available)
#include <musa_bf16.h>    // for __mt_bfloat16 (if available)
#include <cstdint>

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        c[idx] = a[idx] + b[idx];
    }
}

namespace llaisys::ops::musa {

void add(std::byte *c, const std::byte *a, const std::byte *b,
         llaisysDataType_t type, size_t numel) {
    if (numel == 0) return;

    const int block = 256;
    const int grid = (numel + block - 1) / block;

    switch (type) {
        case LLAISYS_DTYPE_F32: {
            float *c_f = reinterpret_cast<float*>(c);
            const float *a_f = reinterpret_cast<const float*>(a);
            const float *b_f = reinterpret_cast<const float*>(b);
            add_kernel<<<grid, block>>>(c_f, a_f, b_f, numel);
            break;
        }
        case LLAISYS_DTYPE_F16: {
            __half *c_h = reinterpret_cast<__half*>(c);
            const __half *a_h = reinterpret_cast<const __half*>(a);
            const __half *b_h = reinterpret_cast<const __half*>(b);
            add_kernel<<<grid, block>>>(c_h, a_h, b_h, numel);
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            __mt_bfloat16 *c_bf = reinterpret_cast<__mt_bfloat16*>(c);
            const __mt_bfloat16 *a_bf = reinterpret_cast<const __mt_bfloat16*>(a);
            const __mt_bfloat16 *b_bf = reinterpret_cast<const __mt_bfloat16*>(b);
            add_kernel<<<grid, block>>>(c_bf, a_bf, b_bf, numel);
            break;
        }
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::musa
