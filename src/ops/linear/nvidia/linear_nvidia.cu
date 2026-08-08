#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

namespace {
constexpr int kTileM = 128; // 每个 block 覆盖的输出维度 m 个数
constexpr int kTileB = 32;  // 每个 block 覆盖的 batch 行数
constexpr int kTileN = 32;  // 内层归约 tile 大小
constexpr int kRM = 4;      // 每线程的 m 累加器数(register tiling)
constexpr int kRB = 4;      // 每线程的 b 累加器数(register tiling)
constexpr int kPad = 1;     // s_w 行 padding,避免 shared memory bank conflict
} // namespace

// 共享内存 + 寄存器 tiling 版 linear:out[b][m] = Σ_n in[b][n] * W[m][n] (+ bias[m])
//
// 演进:naive(每线程 1 输出,weight 步长 16KB 访问)→ smem tiling(每 block 1 行 b,
// weight 重复加载)→ b_tile 复用(每 block 8 行 b)→ 本版本 register tiling。
//
// 本版本每个 block 覆盖 kTileM(128) 个 m × kTileB(32) 行 b,线程布局:
//   m_local = tid % 32(每线程负责 4 个 m:m_local + rm*32,rm∈[0,4))
//   b_group = tid / 32(每线程负责 4 个 b:b_group*4 + rb,rb∈[0,4))
// 每线程 16 个寄存器累加器。内层循环里每个 s_w 值被 4 个 b 的 FMA 复用、
// 每个 s_in 值(广播)被 4 个 m 的 FMA 复用,shared memory 读从"每 FMA 2 次"
// 降到"每 FMA 0.5 次",使 kernel 转为计算受限而不是 smem 带宽受限。
//
// 访存:smem 加载全部 coalesced;计算时 s_w 读 warp 内无 bank conflict
// (m_local 连续 + 行 padding),s_in 读为广播。
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = kTileM;
    constexpr int TILE_B = kTileB;
    constexpr int TILE_N = kTileN;
    constexpr int RM = kRM;
    constexpr int RB = kRB;
    constexpr int STRIDE = TILE_N + kPad; // 33
    __shared__ float s_w[TILE_M * STRIDE];
    __shared__ float s_in[TILE_B * TILE_N];

    const int tid = threadIdx.x;
    const int m_local = tid % 32; // 0..31,warp 内连续
    const int b_group = tid / 32; // 0..7
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t b_tiles = (batch_size + TILE_B - 1) / TILE_B;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t bt = blockIdx.x / m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t b0 = bt * TILE_B;

    float acc[RM][RB];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
            acc[rm][rb] = 0.0f;

    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * TILE_N;
        // in tile:TILE_B × TILE_N,coalesced,越界补 0
        for (int i = tid; i < TILE_B * TILE_N; i += static_cast<int>(blockDim.x)) {
            const int bl = i / TILE_N;
            const int col = i % TILE_N;
            const size_t bb = b0 + static_cast<size_t>(bl);
            const size_t gn = n0 + static_cast<size_t>(col);
            s_in[i] = (bb < batch_size && gn < in_features)
                          ? llaisys::ops::nvidia::to_float(in[bb * in_features + gn])
                          : 0.0f;
        }
        // weight tile:TILE_M × TILE_N,coalesced,越界补 0
        for (int i = tid; i < TILE_M * TILE_N; i += static_cast<int>(blockDim.x)) {
            const int row = i / TILE_N;
            const int col = i % TILE_N;
            const size_t gm = m0 + static_cast<size_t>(row);
            const size_t gn = n0 + static_cast<size_t>(col);
            s_w[row * STRIDE + col] =
                (gm < out_features && gn < in_features)
                    ? llaisys::ops::nvidia::to_float(weight[gm * in_features + gn])
                    : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int n = 0; n < TILE_N; ++n) {
            // s_in 广播:同一 b_group 内 32 线程读相同地址
            float si[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                si[rb] = s_in[(b_group * RB + rb) * TILE_N + n];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                // s_w:每线程的 4 行 m(m_local + rm*32),warp 内 m_local 连续
                const float wv = s_w[(m_local + rm * 32) * STRIDE + n];
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                    acc[rm][rb] += wv * si[rb];
            }
        }
        __syncthreads();
    }

    // 写回:每线程 16 个输出,越界跳过
    for (int rm = 0; rm < RM; ++rm) {
        const size_t m = m0 + static_cast<size_t>(m_local + rm * 32);
        if (m < out_features) {
            for (int rb = 0; rb < RB; ++rb) {
                const size_t b = b0 + static_cast<size_t>(b_group * RB + rb);
                if (b < batch_size) {
                    float v = acc[rm][rb];
                    if (bias)
                        v += llaisys::ops::nvidia::to_float(bias[m]);
                    out[b * out_features + m] = llaisys::ops::nvidia::from_float<T>(v);
                }
            }
        }
    }
}

namespace llaisys::ops::nvidia {

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t batch_size,
            size_t in_features, size_t out_features) {
    const size_t block = (kTileM / kRM) * (kTileB / kRB); // 32 × 8 = 256,与 kernel 内 tid 布局对应
    const size_t m_tiles = (out_features + kTileM - 1) / kTileM;
    const size_t b_tiles = (batch_size + kTileB - 1) / kTileB;
    const size_t grid = b_tiles * m_tiles;
    if (grid == 0)
        return; // 空矩阵:跳过 launch
    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                       reinterpret_cast<const float *>(in),
                                       reinterpret_cast<const float *>(weight),
                                       reinterpret_cast<const float *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                       reinterpret_cast<const llaisys::bf16_t *>(in),
                                       reinterpret_cast<const llaisys::bf16_t *>(weight),
                                       reinterpret_cast<const llaisys::bf16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                       reinterpret_cast<const llaisys::fp16_t *>(in),
                                       reinterpret_cast<const llaisys::fp16_t *>(weight),
                                       reinterpret_cast<const llaisys::fp16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
