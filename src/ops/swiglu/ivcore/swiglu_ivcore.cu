#include "swiglu_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：逐元素算子，同 add —— 每线程一元素 + 完美合并 + dtype 分支提出循环。
// SwiGLU: out = up * gate * sigmoid(gate)，sigmoid 用 expf。

namespace llaisys::ops::ivcore {

__global__ void swiglu_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ gate,
                              const std::byte *__restrict__ up, llaisysDataType_t type, size_t numel) {
    const size_t base = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if (type == LLAISYS_DTYPE_F32) {
        const float *gp = reinterpret_cast<const float *>(gate);
        const float *up_ = reinterpret_cast<const float *>(up);
        float *op = reinterpret_cast<float *>(out);
        for (size_t i = base; i < numel; i += stride) {
            const float g = gp[i];
            op[i] = up_[i] * g / (1.0f + expf(-g));
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *gp = reinterpret_cast<const uint16_t *>(gate);
        const uint16_t *up_ = reinterpret_cast<const uint16_t *>(up);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t i = base; i < numel; i += stride) {
            const float g = __bfloat162float(__ushort_as_bfloat16(gp[i]));
            const float u = __bfloat162float(__ushort_as_bfloat16(up_[i]));
            op[i] = __bfloat16_as_ushort(__float2bfloat16(u * g / (1.0f + expf(-g))));
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *gp = reinterpret_cast<const uint16_t *>(gate);
        const uint16_t *up_ = reinterpret_cast<const uint16_t *>(up);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t i = base; i < numel; i += stride) {
            const float g = __half2float(__ushort_as_half(gp[i]));
            const float u = __half2float(__ushort_as_half(up_[i]));
            op[i] = __half_as_ushort(__float2half(u * g / (1.0f + expf(-g))));
        }
    }
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    const size_t need = (numel + kBlock - 1) / kBlock;
    const size_t grid = need < kMaxGrid ? need : kMaxGrid;
    swiglu_kernel<<<grid ? static_cast<unsigned>(grid) : 1, kBlock>>>(out, gate, up, type, numel);
    sync();
}

} // namespace llaisys::ops::ivcore
