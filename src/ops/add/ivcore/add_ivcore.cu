#include "add_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore（Iluvatar 智铠100 / MR-V100，CoreX SDK）实现。
// 不复用 nvidia 内核。按平台实测特性设计：
//   - ivcore11 后端没有 64/128-bit 向量化内存指令，float4/uint4 会被拆成
//     32-bit 访问，破坏合并。因此用「每线程一个元素、warp 内地址连续」的
//     完美合并访问 + grid-stride 循环覆盖任意元素数；
//   - dtype 分支提出内层循环之外，逐元素不再判类型；
//   - 块大小 512 = 8 个 64 线程 warp。

namespace llaisys::ops::ivcore {

__global__ void add_kernel(std::byte *__restrict__ c, const std::byte *__restrict__ a,
                           const std::byte *__restrict__ b, llaisysDataType_t type, size_t numel) {
    const size_t base = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if (type == LLAISYS_DTYPE_F32) {
        const float *ap = reinterpret_cast<const float *>(a);
        const float *bp = reinterpret_cast<const float *>(b);
        float *cp = reinterpret_cast<float *>(c);
        for (size_t i = base; i < numel; i += stride) {
            cp[i] = ap[i] + bp[i];
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *ap = reinterpret_cast<const uint16_t *>(a);
        const uint16_t *bp = reinterpret_cast<const uint16_t *>(b);
        uint16_t *cp = reinterpret_cast<uint16_t *>(c);
        for (size_t i = base; i < numel; i += stride) {
            cp[i] = __bfloat16_as_ushort(
                __float2bfloat16(__bfloat162float(__ushort_as_bfloat16(ap[i])) +
                                 __bfloat162float(__ushort_as_bfloat16(bp[i]))));
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *ap = reinterpret_cast<const uint16_t *>(a);
        const uint16_t *bp = reinterpret_cast<const uint16_t *>(b);
        uint16_t *cp = reinterpret_cast<uint16_t *>(c);
        for (size_t i = base; i < numel; i += stride) {
            cp[i] = __half_as_ushort(
                __float2half(__half2float(__ushort_as_half(ap[i])) +
                             __half2float(__ushort_as_half(bp[i]))));
        }
    }
}

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    const size_t need = (numel + kBlock - 1) / kBlock;
    const size_t grid = need < kMaxGrid ? need : kMaxGrid;
    add_kernel<<<grid ? static_cast<unsigned>(grid) : 1, kBlock>>>(c, a, b, type, numel);
    sync();
}

} // namespace llaisys::ops::ivcore
