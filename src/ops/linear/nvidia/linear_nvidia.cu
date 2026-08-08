#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace {
constexpr int kTileM = 256; // 每个 block 覆盖的输出维度 m 个数
constexpr int kTileB = 64;  // 每个 block 覆盖的 batch 行数
constexpr int kTileN = 32;  // 内层归约 tile 大小
constexpr int kRM = 8;      // 每线程的 m 累加器数(register tiling)
constexpr int kRB = 8;      // 每线程的 b 累加器数(register tiling)
constexpr int kPad = 1;     // s_w 行 padding,避免 shared memory bank conflict

// ---- tensor-core (WMMA) 配置 ----
constexpr int kTC_TileB = 128;  // 每 block 的 batch 行数
constexpr int kTC_TileO = 128;  // 每 block 的输出维度数
constexpr int kTC_TileK = 32;   // 每 block 的内层归约宽度
constexpr int kTC_WarpsM = 4;   // 沿 batch 方向的 warp 数(128 行 / 32 = 4)
constexpr int kTC_WarpsN = 2;   // 沿输出方向的 warp 数(128 列 / 64 = 2)
constexpr int kTC_FragM = 2;    // 每 warp 在 batch 方向的 16x16 片段数
constexpr int kTC_FragN = 4;    // 每 warp 在输出方向的 16x16 片段数
} // namespace

// 共享内存 + 寄存器 tiling 版 linear:out[b][m] = Σ_n in[b][n] * W[m][n] (+ bias[m])
//
// 演进:naive(每线程 1 输出,weight 步长 16KB 访问)→ smem tiling(每 block 1 行 b,
// weight 重复加载)→ b_tile 复用(每 block 8 行 b)→ 本版本 register tiling。
//
// 本版本每个 block 覆盖 kTileM(256) 个 m × kTileB(64) 行 b,线程布局:
//   m_local = tid % 32(每线程负责 8 个 m:m_local + rm*32,rm∈[0,8))
//   b_group = tid / 32(每线程负责 8 个 b:b_group*8 + rb,rb∈[0,8))
// 每线程 64 个寄存器累加器。内层循环里每个 s_w 值被 8 个 b 的 FMA 复用、
// 每个 s_in 值(广播)被 8 个 m 的 FMA 复用,shared memory 读降到
// "每 FMA 0.25 次",使 kernel 转为计算受限而不是 smem 带宽受限。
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

// fp16/bf16 -> CUDA tensor-core 类型(位复制,两种 16 位格式与 __half /
// __nv_bfloat16 内存布局完全一致)
template <typename T>
__device__ inline uint16_t to_wmma_bits(T v) {
    return v._v;
}

// cp.async:全局 -> shared 的 16B 异步拷贝(仅用于无越界的完整 tile)
__device__ inline void cp_async16(uint16_t *smem, const uint16_t *gmem) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr),
                 "l"(gmem));
}

// WMMA tensor-core GEMM:out[b][o] = Σ_f in[b][f] * weight[o][f] (+ bias[o])
//
// D = in * weight^T 是标准的 row-major A × col-major B 矩阵乘,因此输出
// 不需要转置:matrix_a 片段从 in(按 batch 连续)加载,matrix_b 片段以
// col-major 语义直接加载 weight(weight 的 row-major 布局恰好就是
// weight^T 的 col-major 布局)。累加器保持 FP32,与 cuBLAS 的 f16/bf16
// GEMM 精度行为一致。
template <typename T, typename W>
__global__ void __launch_bounds__(256, 2) linear_mma_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_B = kTC_TileB;
    constexpr int TILE_O = kTC_TileO;
    constexpr int TILE_K = kTC_TileK;
    constexpr int WARPS_M = kTC_WarpsM;
    constexpr int WARPS_N = kTC_WarpsN;
    constexpr int FRAG_M = kTC_FragM;
    constexpr int FRAG_N = kTC_FragN;
    constexpr int BLOCK = WARPS_M * WARPS_N * 32;
    constexpr int WMMA = 16;

    __shared__ uint16_t s_in[2][TILE_B * TILE_K];
    __shared__ uint16_t s_w[2][TILE_O * TILE_K];
    // 每个 warp 一块 16x16 的 epilogue 中转区(FP32 累加 -> 类型转换 + bias)
    __shared__ float s_c[WARPS_M * WARPS_N][WMMA * WMMA];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    const size_t o_tiles = (out_features + TILE_O - 1) / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;

    const bool b_full = b0 + TILE_B <= batch_size;
    const bool o_full = o0 + TILE_O <= out_features;

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, WMMA, WMMA, WMMA, float> acc[FRAG_M][FRAG_N];
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i)
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const size_t k_tiles = (in_features + TILE_K - 1) / TILE_K;

    // 加载第 kt 个 K-tile 到双缓冲的 buf。完整 tile 走 cp.async(与计算重叠),
    // 越界 tile 回退到带边界判断的标量加载。
    auto load_tile = [&](int buf, size_t kt) {
        const size_t k0 = kt * TILE_K;
        const bool interior =
            b_full && o_full && k0 + TILE_K <= in_features;

        if (interior) {
            const uint16_t *gi =
                reinterpret_cast<const uint16_t *>(in) + b0 * in_features + k0;
            const uint16_t *gw =
                reinterpret_cast<const uint16_t *>(weight) + o0 * in_features + k0;
#pragma unroll
            for (int c = tid; c < TILE_B * (TILE_K / 8); c += BLOCK) {
                const int row = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                cp_async16(s_in[buf] + row * TILE_K + ch * 8,
                           gi + row * in_features + ch * 8);
                cp_async16(s_w[buf] + row * TILE_K + ch * 8,
                           gw + row * in_features + ch * 8);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            // in tile:TILE_B × TILE_K,coalesced,越界补 0
            for (int i = tid; i < TILE_B * TILE_K; i += BLOCK) {
                const int bl = i / TILE_K;
                const int kl = i % TILE_K;
                const size_t gb = b0 + static_cast<size_t>(bl);
                const size_t gk = k0 + static_cast<size_t>(kl);
                s_in[buf][bl * TILE_K + kl] =
                    (gb < batch_size && gk < in_features)
                        ? to_wmma_bits(in[gb * in_features + gk])
                        : 0;
            }
            // weight tile:TILE_O × TILE_K,coalesced,越界补 0
            for (int i = tid; i < TILE_O * TILE_K; i += BLOCK) {
                const int ol = i / TILE_K;
                const int kl = i % TILE_K;
                const size_t go = o0 + static_cast<size_t>(ol);
                const size_t gk = k0 + static_cast<size_t>(kl);
                s_w[buf][ol * TILE_K + kl] =
                    (go < out_features && gk < in_features)
                        ? to_wmma_bits(weight[go * in_features + gk])
                        : 0;
            }
        }
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next)
            load_tile(nxt, kt + 1); // 异步预取下一 tile,与当前计算重叠

        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TILE_K; kk += WMMA) {
            wmma::fragment<wmma::matrix_a, WMMA, WMMA, WMMA, W, wmma::row_major> a_frag[FRAG_M];
#pragma unroll
            for (int i = 0; i < FRAG_M; ++i)
                wmma::load_matrix_sync(
                    a_frag[i],
                    reinterpret_cast<const W *>(s_in[cur] + (wm * FRAG_M * WMMA + i * WMMA) * TILE_K + kk),
                    TILE_K);
#pragma unroll
            for (int j = 0; j < FRAG_N; ++j)
            {
                wmma::fragment<wmma::matrix_b, WMMA, WMMA, WMMA, W, wmma::col_major> b_frag;
                wmma::load_matrix_sync(
                    b_frag,
                    reinterpret_cast<const W *>(s_w[cur] + (wn * FRAG_N * WMMA + j * WMMA) * TILE_K + kk),
                    TILE_K);
#pragma unroll
                for (int i = 0; i < FRAG_M; ++i)
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag, acc[i][j]);
            }
        }

        if (has_next)
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    // epilogue:16x16 FP32 片段 -> smem -> 加 bias、转回目标类型、写全局。
    // 中转区按 warp 隔离,只需 warp 内同步,不影响主循环。
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            wmma::store_matrix_sync(&s_c[warp][0], acc[i][j], WMMA, wmma::mem_row_major);
            __syncwarp();
            const size_t row0 = b0 + static_cast<size_t>(wm * FRAG_M * WMMA + i * WMMA);
            const size_t col0 = o0 + static_cast<size_t>(wn * FRAG_N * WMMA + j * WMMA);
            for (int e = lane; e < WMMA * WMMA; e += 32) {
                const size_t gb = row0 + static_cast<size_t>(e >> 4);
                const size_t go = col0 + static_cast<size_t>(e & 15);
                if (gb < batch_size && go < out_features) {
                    float v = s_c[warp][e];
                    if (bias)
                        v += llaisys::ops::nvidia::to_float(bias[go]);
                    out[gb * out_features + go] = llaisys::ops::nvidia::from_float<T>(v);
                }
            }
            __syncwarp();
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
        {
            const size_t tc_grid = ((batch_size + kTC_TileB - 1) / kTC_TileB) *
                                   ((out_features + kTC_TileO - 1) / kTC_TileO);
            linear_mma_kernel<llaisys::bf16_t, __nv_bfloat16><<<tc_grid, kTC_WarpsM * kTC_WarpsN * 32>>>(
                reinterpret_cast<llaisys::bf16_t *>(out),
                reinterpret_cast<const llaisys::bf16_t *>(in),
                reinterpret_cast<const llaisys::bf16_t *>(weight),
                reinterpret_cast<const llaisys::bf16_t *>(bias),
                batch_size, in_features, out_features);
        }
        return;
    case LLAISYS_DTYPE_F16:
        {
            const size_t tc_grid = ((batch_size + kTC_TileB - 1) / kTC_TileB) *
                                   ((out_features + kTC_TileO - 1) / kTC_TileO);
            linear_mma_kernel<llaisys::fp16_t, __half><<<tc_grid, kTC_WarpsM * kTC_WarpsN * 32>>>(
                reinterpret_cast<llaisys::fp16_t *>(out),
                reinterpret_cast<const llaisys::fp16_t *>(in),
                reinterpret_cast<const llaisys::fp16_t *>(weight),
                reinterpret_cast<const llaisys::fp16_t *>(bias),
                batch_size, in_features, out_features);
        }
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
