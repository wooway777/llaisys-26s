#include "argmax_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：两阶段全局归约 argmax，可扩展到大 n。
//
// 注意：实测 ivcore11 上 atomicCAS(unsigned long long) 会使内核挂死，因此
// 不用全局原子归并，改为：
//   阶段 1：每个块扫自己的一段，块内共享内存归约，把 (单调化最大值, 下标) 写回临时缓冲；
//   阶段 2：单个块归约所有块的部分结果，解码写 (max_idx, max_val)。
// 并列时取最小下标（与 CPU/torch 一致）：比较时值相等则下标小者胜。

namespace llaisys::ops::ivcore {

// IEEE754 位模式 -> 与浮点数值大小一致的 uint32（负数翻转全部位）
__device__ __forceinline__ uint32_t mono_float(float f) {
    const uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// 比较两个候选：(mono, idx)，值大者胜，并列取 idx 小者
__device__ __forceinline__ bool better(uint32_t mono_a, uint32_t idx_a, uint32_t mono_b, uint32_t idx_b) {
    return (mono_a > mono_b) || (mono_a == mono_b && idx_a < idx_b);
}

template <typename IO>
__global__ void argmax_stage1_kernel(const std::byte *__restrict__ vals, size_t n,
                                     uint32_t *__restrict__ part_mono, uint32_t *__restrict__ part_idx,
                                     size_t seg) {
    __shared__ float s_best[kBlock];
    __shared__ uint32_t s_idx[kBlock];
    const int tid = threadIdx.x;
    const size_t begin = (size_t)blockIdx.x * seg;
    const size_t end = begin + seg < n ? begin + seg : n;

    float best = -__int_as_float(0x7f800000);
    uint32_t best_i = 0xFFFFFFFFu;
    for (size_t i = begin + tid; i < end; i += kBlock) {
        const float v = IO::ld(vals, i);
        if (v > best) {
            best = v;
            best_i = static_cast<uint32_t>(i);
        }
    }
    s_best[tid] = best;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s && better(mono_float(s_best[tid + s]), s_idx[tid + s],
                              mono_float(s_best[tid]), s_idx[tid])) {
            s_best[tid] = s_best[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_mono[blockIdx.x] = mono_float(s_best[0]);
        part_idx[blockIdx.x] = s_idx[0];
    }
}

__global__ void argmax_stage2_kernel(const uint32_t *__restrict__ part_mono,
                                     const uint32_t *__restrict__ part_idx, uint32_t nb,
                                     std::byte *__restrict__ max_val, int64_t *__restrict__ max_idx,
                                     llaisysDataType_t type) {
    __shared__ float s_best[kBlock];
    __shared__ uint32_t s_idx[kBlock];
    const int tid = threadIdx.x;

    // 每个线程 grid-stride 归约自己的部分，再块内归约（nb 可能超过块大小）
    float best = -__int_as_float(0x7f800000);
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t b = tid; b < nb; b += blockDim.x) {
        if (better(part_mono[b], part_idx[b], mono_float(best), best_i)) {
            best = __uint_as_float(part_mono[b] & 0x80000000u ? (part_mono[b] & 0x7FFFFFFFu)
                                                              : ~part_mono[b]);
            best_i = part_idx[b];
        }
    }
    s_best[tid] = best;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && better(mono_float(s_best[tid + s]), s_idx[tid + s],
                              mono_float(s_best[tid]), s_idx[tid])) {
            s_best[tid] = s_best[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *max_idx = static_cast<int64_t>(s_idx[0]);
        st_float(max_val, type, s_best[0]);
    }
}

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t n) {
    if (n == 0) {
        return;
    }
    const size_t nb = (n + kBlock - 1) / kBlock;
    const size_t nblocks = nb < kMaxGrid ? nb : kMaxGrid;
    const size_t seg = (n + nblocks - 1) / nblocks;

    uint32_t *part_mono = nullptr, *part_idx = nullptr;
    cudaMalloc(&part_mono, nblocks * sizeof(uint32_t));
    cudaMalloc(&part_idx, nblocks * sizeof(uint32_t));

    const unsigned g = static_cast<unsigned>(nblocks);
    if (type == LLAISYS_DTYPE_F32) {
        argmax_stage1_kernel<F32IO><<<g, kBlock>>>(vals, n, part_mono, part_idx, seg);
    } else if (type == LLAISYS_DTYPE_BF16) {
        argmax_stage1_kernel<BF16IO><<<g, kBlock>>>(vals, n, part_mono, part_idx, seg);
    } else {
        argmax_stage1_kernel<F16IO><<<g, kBlock>>>(vals, n, part_mono, part_idx, seg);
    }
    argmax_stage2_kernel<<<1, kBlock>>>(part_mono, part_idx, static_cast<uint32_t>(nblocks),
                                        max_val, reinterpret_cast<int64_t *>(max_idx), type);
    cudaFree(part_mono);
    cudaFree(part_idx);
    sync();
}

} // namespace llaisys::ops::ivcore
