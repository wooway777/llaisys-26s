#include "rms_norm_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：每行一个 block，块内归约 mean(x^2)，再逐元素缩放。
// 内存访问沿 dim 维按 blockDim 步进，warp 内连续（完美合并）；dtype 分支提出循环。
// RMSNorm: out = x / sqrt(mean(x^2) + eps) * weight

namespace llaisys::ops::ivcore {

__global__ void rms_norm_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ in,
                                const std::byte *__restrict__ weight, llaisysDataType_t type,
                                size_t rows, size_t dim, float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    extern __shared__ float s_sum[];
    const int tid = threadIdx.x;
    const size_t rowoff = row * dim;

    // 阶段 1：块内归约 sum(x^2)
    float local = 0.0f;
    if (type == LLAISYS_DTYPE_F32) {
        const float *ip = reinterpret_cast<const float *>(in);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const float x = ip[rowoff + j];
            local += x * x;
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const float x = __bfloat162float(__ushort_as_bfloat16(ip[rowoff + j]));
            local += x * x;
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const float x = __half2float(__ushort_as_half(ip[rowoff + j]));
            local += x * x;
        }
    }
    s_sum[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_sum[0] = rsqrtf(s_sum[0] / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    // 阶段 2：逐元素缩放
    if (type == LLAISYS_DTYPE_F32) {
        const float *ip = reinterpret_cast<const float *>(in);
        const float *wp = reinterpret_cast<const float *>(weight);
        float *op = reinterpret_cast<float *>(out);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const size_t o = rowoff + j;
            op[o] = ip[o] * inv * wp[j];
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(weight);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const size_t o = rowoff + j;
            const float x = __bfloat162float(__ushort_as_bfloat16(ip[o]));
            const float w = __bfloat162float(__ushort_as_bfloat16(wp[j]));
            op[o] = __bfloat16_as_ushort(__float2bfloat16(x * inv * w));
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(weight);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t j = tid; j < dim; j += blockDim.x) {
            const size_t o = rowoff + j;
            const float x = __half2float(__ushort_as_half(ip[o]));
            const float w = __half2float(__ushort_as_half(wp[j]));
            op[o] = __half_as_ushort(__float2half(x * inv * w));
        }
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type,
              size_t rows, size_t dim, float eps) {
    rms_norm_kernel<<<rows, kBlock, kBlock * sizeof(float)>>>(out, in, weight, type, rows, dim, eps);
    sync();
}

} // namespace llaisys::ops::ivcore
