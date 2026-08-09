#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda.h>
#include <cuda/barrier>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

namespace {
constexpr int kTileM = 128; // 每个 block 覆盖的输出维度 m 个数
constexpr int kTileB = 64;  // 每个 block 覆盖的 batch 行数
constexpr int kTileN = 32;  // 内层归约 tile 大小
constexpr int kRM = 8;      // 每线程的 m 累加器数(register tiling)
constexpr int kRB = 8;      // 每线程的 b 累加器数(register tiling)
constexpr int kF32Threads = (kTileM / kRM) * (kTileB / kRB); // 128
constexpr int kF32Stride = kTileN + 4; // 36,4 对齐以支持 LDS.128

// ---- Hopper WGMMA (sm_90a) 配置 ----
constexpr int kWG_TileB = 64;   // 每 block 的 batch 行数 (WGMMA M)
constexpr int kWG_TileO = 128;  // 每 block 的输出维度数 (WGMMA N)
constexpr int kWG_TileK = 128;  // 每 stage 的 K 宽度
constexpr int kWG_Threads = 128;
} // namespace

// cp.async:全局 -> shared 的 16B 异步拷贝(fp32,4 floats)
__device__ inline void cp_async_f32(float *smem, const float *gmem) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr),
                 "l"(gmem));
}
// cp.async:全局 -> shared 的 4B 异步拷贝(用于带 padding 的 s_w 行)
__device__ inline void cp_async_f32_4(float *smem, const float *gmem) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(saddr),
                 "l"(gmem));
}

// fp32 共享内存 + 寄存器 tiling 版 linear。
//
// 每个 block 覆盖 kTileM(128) 个 m × kTileB(64) 行 b,128 线程,每线程 8x8=64
// 个 FP32 累加器。s_w 带 padding 行存 smem,计算时 s_w 读为 16 lane 连续 m、
// 无 bank conflict;配合 float4 向量化 FMA。
// 使用 cp.async 双缓冲把下一 K-tile 的 global 加载与当前计算重叠。
template <typename T>
__global__ void __launch_bounds__(kF32Threads, 4) linear_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = kTileM;
    constexpr int TILE_B = kTileB;
    constexpr int TILE_N = kTileN;
    constexpr int RM = kRM;
    constexpr int RB = kRB;
    constexpr int BLOCK = kF32Threads;
    constexpr int STRIDE = kF32Stride;
    extern __shared__ __align__(16) float smem_f32[];
    float *s_w = smem_f32;                        // [2][TILE_M*STRIDE]
    float *s_in = smem_f32 + 2 * TILE_M * STRIDE; // [2][TILE_B*TILE_N]

    const int tid = threadIdx.x;
    const int m_local = tid % (TILE_M / RM); // 0..15
    const int b_group = tid / (TILE_M / RM); // 0..7
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t bt = blockIdx.x / m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t b0 = bt * TILE_B;
    const bool m_full = m0 + TILE_M <= out_features;
    const bool b_full = b0 + TILE_B <= batch_size;

    float acc[RM][RB];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
            acc[rm][rb] = 0.0f;

    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;

    auto load_tile = [&](int buf, size_t nt) {
        const size_t n0 = nt * TILE_N;
        const bool interior =
            m_full && b_full && n0 + TILE_N <= in_features;
        if (interior) {
            const float *gi = reinterpret_cast<const float *>(in) +
                              b0 * in_features + n0;
            const float *gw = reinterpret_cast<const float *>(weight) +
                              m0 * in_features + n0;
#pragma unroll
            for (int c = tid; c < TILE_B * (TILE_N / 4); c += BLOCK) {
                const int r = c / (TILE_N / 4);
                const int ch = c % (TILE_N / 4);
                cp_async_f32(&s_in[buf * TILE_B * TILE_N + r * TILE_N + ch * 4],
                             gi + r * in_features + ch * 4);
            }
#pragma unroll
            for (int c = tid; c < TILE_M * TILE_N; c += BLOCK) {
                const int m = c / TILE_N;
                const int n = c % TILE_N;
                cp_async_f32_4(&s_w[buf * TILE_M * STRIDE + m * STRIDE + n],
                               gw + m * in_features + n);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            for (int i = tid; i < TILE_B * TILE_N; i += BLOCK) {
                const int bl = i / TILE_N;
                const int col = i % TILE_N;
                const size_t gb = b0 + static_cast<size_t>(bl);
                const size_t gn = n0 + static_cast<size_t>(col);
                s_in[buf * TILE_B * TILE_N + i] =
                    (gb < batch_size && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              in[gb * in_features + gn])
                        : 0.0f;
            }
            for (int i = tid; i < TILE_M * TILE_N; i += BLOCK) {
                const int m = i / TILE_N;
                const int n = i % TILE_N;
                const size_t gm = m0 + static_cast<size_t>(m);
                const size_t gn = n0 + static_cast<size_t>(n);
                s_w[buf * TILE_M * STRIDE + m * STRIDE + n] =
                    (gm < out_features && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              weight[gm * in_features + gn])
                        : 0.0f;
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const int cur = static_cast<int>(nt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = nt + 1 < n_tiles;
        if (has_next)
            load_tile(nxt, nt + 1);
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int n4 = 0; n4 < TILE_N / 4; ++n4) {
            float4 si[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                si[rb] = *reinterpret_cast<const float4 *>(
                    &s_in[cur * TILE_B * TILE_N +
                          (b_group * RB + rb) * TILE_N + n4 * 4]);
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const float4 wv = *reinterpret_cast<const float4 *>(
                    &s_w[cur * TILE_M * STRIDE +
                         (m_local + rm * (TILE_M / RM)) * STRIDE + n4 * 4]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    acc[rm][rb] += wv.x * si[rb].x;
                    acc[rm][rb] += wv.y * si[rb].y;
                    acc[rm][rb] += wv.z * si[rb].z;
                    acc[rm][rb] += wv.w * si[rb].w;
                }
            }
        }
        __syncthreads();
    }

    for (int rm = 0; rm < RM; ++rm) {
        const size_t m = m0 + static_cast<size_t>(m_local + rm * (TILE_M / RM));
        if (m < out_features) {
            for (int rb = 0; rb < RB; ++rb) {
                const size_t b = b0 + static_cast<size_t>(b_group * RB + rb);
                if (b < batch_size) {
                    float v = acc[rm][rb];
                    if (bias)
                        v += llaisys::ops::nvidia::to_float(bias[m]);
                    out[b * out_features + m] =
                        llaisys::ops::nvidia::from_float<T>(v);
                }
            }
        }
    }
}

// fp32 小 tile 版本:64x64,每线程 4x8=32 累加器,128 线程。
// grid 512,6 blocks/SM,消除 0.82 waves 的尾部空置。
template <typename T>
__global__ void __launch_bounds__(kF32Threads, 6) linear_kernel_small(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = 64;
    constexpr int TILE_B = 64;
    constexpr int TILE_N = 32;
    constexpr int RM = 4;
    constexpr int RB = 8;
    constexpr int BLOCK = kF32Threads;
    constexpr int STRIDE = kF32Stride;
    extern __shared__ __align__(16) float smem_f32_s[];
    float *s_w = smem_f32_s;                        // [2][TILE_M*STRIDE]
    float *s_in = smem_f32_s + 2 * TILE_M * STRIDE; // [2][TILE_B*TILE_N]

    const int tid = threadIdx.x;
    const int m_local = tid % (TILE_M / RM); // 0..15
    const int b_group = tid / (TILE_M / RM); // 0..7
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t bt = blockIdx.x / m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t b0 = bt * TILE_B;
    const bool m_full = m0 + TILE_M <= out_features;
    const bool b_full = b0 + TILE_B <= batch_size;

    float acc[RM][RB];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
            acc[rm][rb] = 0.0f;

    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;

    auto load_tile = [&](int buf, size_t nt) {
        const size_t n0 = nt * TILE_N;
        const bool interior =
            m_full && b_full && n0 + TILE_N <= in_features;
        if (interior) {
            const float *gi = reinterpret_cast<const float *>(in) +
                              b0 * in_features + n0;
            const float *gw = reinterpret_cast<const float *>(weight) +
                              m0 * in_features + n0;
#pragma unroll
            for (int c = tid; c < TILE_B * (TILE_N / 4); c += BLOCK) {
                const int r = c / (TILE_N / 4);
                const int ch = c % (TILE_N / 4);
                cp_async_f32(&s_in[buf * TILE_B * TILE_N + r * TILE_N + ch * 4],
                             gi + r * in_features + ch * 4);
            }
#pragma unroll
            for (int c = tid; c < TILE_M * TILE_N; c += BLOCK) {
                const int m = c / TILE_N;
                const int n = c % TILE_N;
                cp_async_f32_4(&s_w[buf * TILE_M * STRIDE + m * STRIDE + n],
                               gw + m * in_features + n);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            for (int i = tid; i < TILE_B * TILE_N; i += BLOCK) {
                const int bl = i / TILE_N;
                const int col = i % TILE_N;
                const size_t gb = b0 + static_cast<size_t>(bl);
                const size_t gn = n0 + static_cast<size_t>(col);
                s_in[buf * TILE_B * TILE_N + i] =
                    (gb < batch_size && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              in[gb * in_features + gn])
                        : 0.0f;
            }
            for (int i = tid; i < TILE_M * TILE_N; i += BLOCK) {
                const int m = i / TILE_N;
                const int n = i % TILE_N;
                const size_t gm = m0 + static_cast<size_t>(m);
                const size_t gn = n0 + static_cast<size_t>(n);
                s_w[buf * TILE_M * STRIDE + m * STRIDE + n] =
                    (gm < out_features && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              weight[gm * in_features + gn])
                        : 0.0f;
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const int cur = static_cast<int>(nt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = nt + 1 < n_tiles;
        if (has_next)
            load_tile(nxt, nt + 1);
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int n4 = 0; n4 < TILE_N / 4; ++n4) {
            float4 si[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                si[rb] = *reinterpret_cast<const float4 *>(
                    &s_in[cur * TILE_B * TILE_N +
                          (b_group * RB + rb) * TILE_N + n4 * 4]);
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const float4 wv = *reinterpret_cast<const float4 *>(
                    &s_w[cur * TILE_M * STRIDE +
                         (m_local + rm * (TILE_M / RM)) * STRIDE + n4 * 4]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    acc[rm][rb] += wv.x * si[rb].x;
                    acc[rm][rb] += wv.y * si[rb].y;
                    acc[rm][rb] += wv.z * si[rb].z;
                    acc[rm][rb] += wv.w * si[rb].w;
                }
            }
        }
        __syncthreads();
    }

    for (int rm = 0; rm < RM; ++rm) {
        const size_t m = m0 + static_cast<size_t>(m_local + rm * (TILE_M / RM));
        if (m < out_features) {
            for (int rb = 0; rb < RB; ++rb) {
                const size_t b = b0 + static_cast<size_t>(b_group * RB + rb);
                if (b < batch_size) {
                    float v = acc[rm][rb];
                    if (bias)
                        v += llaisys::ops::nvidia::to_float(bias[m]);
                    out[b * out_features + m] =
                        llaisys::ops::nvidia::from_float<T>(v);
                }
            }
        }
    }
}

// decode 阶段 batch=1 的 GEMV:out[o] = Σ_f in[f] * W[o][f]。
// 每 block 算 TILE_O 个输出(一个线程一个),smem 按 64 宽 K tile 复用 W。
template <typename T>
__device__ inline uint16_t to_wmma_bits(T v);
__device__ inline void cp_async16(uint16_t *smem, const uint16_t *gmem);

template <typename T, typename W>
__global__ void __launch_bounds__(128) linear_gemv_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t in_features, size_t out_features) {
    constexpr int TILE_O = 128;
    constexpr int TILE_K = 64;
    constexpr int STRIDE = TILE_K + 8; // 72:16B cp.async 对齐
    constexpr int BLOCK = 128;
    extern __shared__ __align__(16) uint16_t smem_gemv[];
    uint16_t *s_w = smem_gemv;                         // [2][TILE_O*STRIDE]
    uint16_t *s_in = smem_gemv + 2 * TILE_O * STRIDE;  // [2][TILE_K]

    const int tid = threadIdx.x;
    const size_t o_tiles = (out_features + TILE_O - 1) / TILE_O;
    const size_t m = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t o = ot * TILE_O + tid;
    float acc = 0.0f;
    const size_t o0 = ot * TILE_O;
    const uint16_t *in_row =
        reinterpret_cast<const uint16_t *>(in) + m * in_features;
    const bool o_full = o0 + TILE_O <= out_features;
    const size_t k_tiles = (in_features + TILE_K - 1) / TILE_K;

    auto load_tile = [&](int buf, size_t kt) {
        const size_t k0 = kt * TILE_K;
        const bool interior = o_full && k0 + TILE_K <= in_features;
        if (interior) {
            const uint16_t *gw =
                reinterpret_cast<const uint16_t *>(weight) +
                o0 * in_features + k0;
#pragma unroll
            for (int i = tid; i < TILE_O * (TILE_K / 8); i += BLOCK) {
                const int row = i / (TILE_K / 8);
                const int ch = i % (TILE_K / 8);
                cp_async16(&s_w[buf * TILE_O * STRIDE + row * STRIDE + ch * 8],
                           gw + row * in_features + ch * 8);
            }
            if (tid < TILE_K / 8) {
            const uint16_t *gi = in_row + k0;
                cp_async16(&s_in[buf * TILE_K + tid * 8], gi + tid * 8);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            for (int i = tid; i < TILE_O * TILE_K; i += BLOCK) {
                const int row = i / TILE_K;
                const int col = i % TILE_K;
                const size_t go = o0 + row;
                const size_t gk = k0 + col;
                s_w[buf * TILE_O * STRIDE + row * STRIDE + col] =
                    (go < out_features && gk < in_features)
                        ? to_wmma_bits(weight[go * in_features + gk])
                        : 0;
            }
            if (tid < TILE_K)
                s_in[buf * TILE_K + tid] =
                    (k0 + tid < in_features) ? in_row[k0 + tid] : 0;
            asm volatile("cp.async.commit_group;\n");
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
            load_tile(nxt, kt + 1);
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (o < out_features) {
            const W *wrow = reinterpret_cast<const W *>(
                s_w + cur * TILE_O * STRIDE + tid * STRIDE);
            const W *sin = reinterpret_cast<const W *>(s_in + cur * TILE_K);
#pragma unroll
            for (int k = 0; k < TILE_K; ++k)
                acc += llaisys::ops::nvidia::to_float(wrow[k]) *
                       llaisys::ops::nvidia::to_float(sin[k]);
        }
        __syncthreads();
    }

    if (o < out_features) {
        if (bias)
            acc += llaisys::ops::nvidia::to_float(bias[o]);
        out[m * out_features + o] = llaisys::ops::nvidia::from_float<T>(acc);
    }
}

// fp32 256 线程版:128x64 tile,每线程 4x8=32 累加器,3 blocks/SM => 24 warps。
template <typename T>
__global__ void __launch_bounds__(kF32Threads * 2, 3) linear_kernel_256(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = 128;
    constexpr int TILE_B = 64;
    constexpr int TILE_N = 32;
    constexpr int RM = 4;
    constexpr int RB = 8;
    constexpr int BLOCK = kF32Threads * 2;
    constexpr int STRIDE = kF32Stride;
    extern __shared__ __align__(16) float smem_f32_256[];
    float *s_w = smem_f32_256;                         // [2][TILE_M*STRIDE]
    float *s_in = smem_f32_256 + 2 * TILE_M * STRIDE;  // [2][TILE_B*TILE_N]

    const int tid = threadIdx.x;
    const int m_local = tid % (TILE_M / RM); // 0..31
    const int b_group = tid / (TILE_M / RM); // 0..7
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t bt = blockIdx.x / m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t b0 = bt * TILE_B;
    const bool m_full = m0 + TILE_M <= out_features;
    const bool b_full = b0 + TILE_B <= batch_size;

    float acc[RM][RB];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
            acc[rm][rb] = 0.0f;

    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;

    auto load_tile = [&](int buf, size_t nt) {
        const size_t n0 = nt * TILE_N;
        const bool interior =
            m_full && b_full && n0 + TILE_N <= in_features;
        if (interior) {
            const float *gi = reinterpret_cast<const float *>(in) +
                              b0 * in_features + n0;
            const float *gw = reinterpret_cast<const float *>(weight) +
                              m0 * in_features + n0;
#pragma unroll
            for (int c = tid; c < TILE_B * (TILE_N / 4); c += BLOCK) {
                const int r = c / (TILE_N / 4);
                const int ch = c % (TILE_N / 4);
                cp_async_f32(&s_in[buf * TILE_B * TILE_N + r * TILE_N + ch * 4],
                             gi + r * in_features + ch * 4);
            }
#pragma unroll
            for (int c = tid; c < TILE_M * TILE_N; c += BLOCK) {
                const int m = c / TILE_N;
                const int n = c % TILE_N;
                cp_async_f32_4(&s_w[buf * TILE_M * STRIDE + m * STRIDE + n],
                               gw + m * in_features + n);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            for (int i = tid; i < TILE_B * TILE_N; i += BLOCK) {
                const int bl = i / TILE_N;
                const int col = i % TILE_N;
                const size_t gb = b0 + static_cast<size_t>(bl);
                const size_t gn = n0 + static_cast<size_t>(col);
                s_in[buf * TILE_B * TILE_N + i] =
                    (gb < batch_size && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              in[gb * in_features + gn])
                        : 0.0f;
            }
            for (int i = tid; i < TILE_M * TILE_N; i += BLOCK) {
                const int m = i / TILE_N;
                const int n = i % TILE_N;
                const size_t gm = m0 + static_cast<size_t>(m);
                const size_t gn = n0 + static_cast<size_t>(n);
                s_w[buf * TILE_M * STRIDE + m * STRIDE + n] =
                    (gm < out_features && gn < in_features)
                        ? llaisys::ops::nvidia::to_float(
                              weight[gm * in_features + gn])
                        : 0.0f;
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const int cur = static_cast<int>(nt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = nt + 1 < n_tiles;
        if (has_next)
            load_tile(nxt, nt + 1);
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int n4 = 0; n4 < TILE_N / 4; ++n4) {
            float4 si[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                si[rb] = *reinterpret_cast<const float4 *>(
                    &s_in[cur * TILE_B * TILE_N +
                          (b_group * RB + rb) * TILE_N + n4 * 4]);
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const float4 wv = *reinterpret_cast<const float4 *>(
                    &s_w[cur * TILE_M * STRIDE +
                         (m_local + rm * (TILE_M / RM)) * STRIDE + n4 * 4]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    acc[rm][rb] += wv.x * si[rb].x;
                    acc[rm][rb] += wv.y * si[rb].y;
                    acc[rm][rb] += wv.z * si[rb].z;
                    acc[rm][rb] += wv.w * si[rb].w;
                }
            }
        }
        __syncthreads();
    }

    for (int rm = 0; rm < RM; ++rm) {
        const size_t m = m0 + static_cast<size_t>(m_local + rm * (TILE_M / RM));
        if (m < out_features) {
            for (int rb = 0; rb < RB; ++rb) {
                const size_t b = b0 + static_cast<size_t>(b_group * RB + rb);
                if (b < batch_size) {
                    float v = acc[rm][rb];
                    if (bias)
                        v += llaisys::ops::nvidia::to_float(bias[m]);
                    out[b * out_features + m] =
                        llaisys::ops::nvidia::from_float<T>(v);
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

// epilogue 里把两个相邻 f16/bf16 输出打包成一次 32 位写
template <typename T>
__device__ inline void store_f16_pair(T *out, size_t idx, float a, float b,
                                      const T *bias, size_t col) {
    if (bias) {
        a += llaisys::ops::nvidia::to_float(bias[col]);
        b += llaisys::ops::nvidia::to_float(bias[col + 1]);
    }
    const uint16_t lo = llaisys::ops::nvidia::from_float<T>(a)._v;
    const uint16_t hi = llaisys::ops::nvidia::from_float<T>(b)._v;
    *reinterpret_cast<uint32_t *>(out + idx) =
        static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// 通用输出:16 位打包写,f32 标量写(用于 BF16 拆分 GEMM 的 f32 输出)
template <typename T>
__device__ inline void store_out_pair(T *out, size_t idx, float a, float b,
                                      const T *bias, size_t col) {
    if constexpr (sizeof(T) == 2) {
        store_f16_pair(out, idx, a, b, bias, col);
    } else {
        if (bias) {
            a += llaisys::ops::nvidia::to_float(bias[col]);
            b += llaisys::ops::nvidia::to_float(bias[col + 1]);
        }
        out[idx] = llaisys::ops::nvidia::from_float<T>(a);
        out[idx + 1] = llaisys::ops::nvidia::from_float<T>(b);
    }
}

// WGMMA smem 描述符 (K-major, 无 swizzle 的 8 行交错布局)。
// lbo_enc = 行数(64/128),对应 LBO = rows*16B;SBO 固定为 128B。
template <typename W>
__device__ __forceinline__ uint64_t wgmma_desc(const W *ptr, int lbo_enc) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = static_cast<uint64_t>(addr >> 4) & 0x3FFF;
    desc |= static_cast<uint64_t>(lbo_enc) << 16;
    desc |= static_cast<uint64_t>(8) << 32; // SBO: 128B
    return desc;
}

// 128B swizzle (K-major) 描述符:TMA 写入的 swizzle 布局。
// SBO 固定为 1024B(8 行一组);LBO 在 swizzle 模式下不使用(固定 1)。
template <typename W>
__device__ __forceinline__ uint64_t wgmma_swizzle_desc(const W *ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = static_cast<uint64_t>(addr >> 4) & 0x3FFF;
    desc |= static_cast<uint64_t>(1) << 16;
    desc |= static_cast<uint64_t>(64) << 32;
    desc |= static_cast<uint64_t>(1) << 62;
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <bool IS_BF16>
__device__ __forceinline__ void wgmma_mma128(float (&d)[8][8], uint64_t da, uint64_t db) {
    if constexpr (IS_BF16) {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
            " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
            " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
            " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
            " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
            " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
            " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
            " %64, %65, %66, %67, %68, %69, %70;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
              "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
              "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
              "+f"(d[3][6]), "+f"(d[3][7]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
              "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]), "+f"(d[5][0]), "+f"(d[5][1]),
              "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
              "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]),
              "+f"(d[6][6]), "+f"(d[6][7]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
              "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    } else {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
            " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
            " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
            " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
            " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
            " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
            " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
            " %64, %65, %66, %67, %68, %69, %70;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
              "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
              "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
              "+f"(d[3][6]), "+f"(d[3][7]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
              "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]), "+f"(d[5][0]), "+f"(d[5][1]),
              "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
              "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]),
              "+f"(d[6][6]), "+f"(d[6][7]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
              "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void wgmma_mma64(float (&d)[4][8], uint64_t da, uint64_t db) {
    if constexpr (IS_BF16) {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
            " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
            " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
            " %32, %33, %34, %35, %36, %37, %38;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
              "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
              "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
              "+f"(d[3][6]), "+f"(d[3][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    } else {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
            " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
            " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
            " %32, %33, %34, %35, %36, %37, %38;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
              "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
              "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
              "+f"(d[3][6]), "+f"(d[3][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void wgmma_mma32(float (&d)[2][8], uint64_t da, uint64_t db) {
    if constexpr (IS_BF16) {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15},"
            " %16, %17, %18, %19, %20, %21, %22;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    } else {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
            "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
            " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15},"
            " %16, %17, %18, %19, %20, %21, %22;\n"
            "}\n"
            : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
              "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
              "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7])
            : "l"(da), "l"(db), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
    }
}

// Hopper WGMMA GEMM:out[b][o] = Σ_f in[b][f] * weight[o][f] (+ bias[o])
//
// A/B 以 K-major 无 swizzle 的 "8 行交错" 布局写入 smem:
//   A(64xK): dst = (row&7)*8 + (ch)*512 + (row>>3)*64   (元素)
//   B(128xK):dst = (row&7)*8 + (ch)*1024 + (row>>3)*64
// 描述符 LBO = rows*16B,SBO = 128B,layout type = 0。
// 每 stage 发 8 条 m64n128k16 WGMMA,FP32 累加。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads, 2) linear_wgmma_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_B = kWG_TileB;
    constexpr int TILE_O = kWG_TileO;
    constexpr int TILE_K = 64;
    constexpr int BLOCK = kWG_Threads;
    constexpr int NBUF = 2;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *s_in = smem;
    uint16_t *s_w = smem + NBUF * TILE_B * TILE_K;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t o_tiles = (out_features + TILE_O - 1) / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;
    const bool b_full = b0 + TILE_B <= batch_size;
    const bool o_full = o0 + TILE_O <= out_features;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = (in_features + TILE_K - 1) / TILE_K;

    auto load_tile = [&](int buf, size_t kt) {
        const size_t k0 = kt * TILE_K;
        const bool interior = b_full && o_full && k0 + TILE_K <= in_features;
        if (interior) {
            const uint16_t *gi =
                reinterpret_cast<const uint16_t *>(in) + b0 * in_features + k0;
            const uint16_t *gw =
                reinterpret_cast<const uint16_t *>(weight) + o0 * in_features + k0;
#pragma unroll 1
            for (int c = tid; c < TILE_B * (TILE_K / 8); c += BLOCK) {
                const int r = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 512 + (r >> 3) * 64;
                cp_async16(&s_in[buf * TILE_B * TILE_K + dst], gi + r * in_features + ch * 8);
            }
#pragma unroll 1
            for (int c = tid; c < TILE_O * (TILE_K / 8); c += BLOCK) {
                const int r = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 1024 + (r >> 3) * 64;
                cp_async16(&s_w[buf * TILE_O * TILE_K + dst], gw + r * in_features + ch * 8);
            }
        } else {
            for (int i = tid; i < TILE_B * TILE_K; i += BLOCK) {
                const int r = i / TILE_K;
                const int col = i % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 512 + (r >> 3) * 64;
                const size_t gb = b0 + static_cast<size_t>(r);
                const size_t gk = k0 + static_cast<size_t>(col);
                s_in[buf * TILE_B * TILE_K + dst] =
                    (gb < batch_size && gk < in_features)
                        ? to_wmma_bits(in[gb * in_features + gk])
                        : 0;
            }
            for (int i = tid; i < TILE_O * TILE_K; i += BLOCK) {
                const int r = i / TILE_K;
                const int col = i % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 1024 + (r >> 3) * 64;
                const size_t go = o0 + static_cast<size_t>(r);
                const size_t gk = k0 + static_cast<size_t>(col);
                s_w[buf * TILE_O * TILE_K + dst] =
                    (go < out_features && gk < in_features)
                        ? to_wmma_bits(weight[go * in_features + gk])
                        : 0;
            }
        }
        // 统一提交一组 cp.async(标量路径提交空组,保持 wait_group 计数一致)
        asm volatile("cp.async.commit_group;\n");
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1)
                wgmma_wait(); // nxt 缓冲的上一轮 WGMMA 必须完成才能被覆盖
            load_tile(nxt, kt + 1);
        }
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        wgmma_fence();
        uint64_t da = wgmma_desc(
            reinterpret_cast<const W *>(s_in + cur * TILE_B * TILE_K), TILE_B);
        uint64_t db = wgmma_desc(
            reinterpret_cast<const W *>(s_w + cur * TILE_O * TILE_K), TILE_O);
#pragma unroll
        for (int kk = 0; kk < TILE_K / 16; ++kk) {
            wgmma_mma128<IS_BF16>(acc, da, db);
            da += TILE_B * 2;   // 每个 k16 前进 2*LBO(64 行 => 2*1024B)
            db += TILE_O * 2;   // 每个 k16 前进 2*LBO(128 行 => 2*2048B)
        }
        wgmma_commit();
    }
    wgmma_wait();

    // epilogue:WGMMA 累加器布局直接写全局,加 bias 并转回目标类型。
    const int row = warp * 16 + lane / 4;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][0];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb0 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][1];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb0 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][4];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb0 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][5];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb0 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
        if (gb1 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][2];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb1 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][3];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb1 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][6];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb1 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][7];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb1 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

// 64x64 tile 变体:更小的 N 与更少累加器寄存器,换取更高 block 占用。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads, 3) linear_wgmma64_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_B = kWG_TileB;
    constexpr int TILE_O = 64;
    constexpr int TILE_K = kWG_TileK;
    constexpr int BLOCK = kWG_Threads;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *s_in = smem;
    uint16_t *s_w = smem + 2 * TILE_B * TILE_K;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t o_tiles = (out_features + TILE_O - 1) / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;
    const bool b_full = b0 + TILE_B <= batch_size;
    const bool o_full = o0 + TILE_O <= out_features;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = (in_features + TILE_K - 1) / TILE_K;

    auto load_tile = [&](int buf, size_t kt) {
        const size_t k0 = kt * TILE_K;
        const bool interior = b_full && o_full && k0 + TILE_K <= in_features;
        if (interior) {
            const uint16_t *gi =
                reinterpret_cast<const uint16_t *>(in) + b0 * in_features + k0;
            const uint16_t *gw =
                reinterpret_cast<const uint16_t *>(weight) + o0 * in_features + k0;
#pragma unroll
            for (int c = tid; c < TILE_B * (TILE_K / 8); c += BLOCK) {
                const int r = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 512 + (r >> 3) * 64;
                cp_async16(&s_in[buf * TILE_B * TILE_K + dst], gi + r * in_features + ch * 8);
            }
#pragma unroll
            for (int c = tid; c < TILE_O * (TILE_K / 8); c += BLOCK) {
                const int r = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 512 + (r >> 3) * 64;
                cp_async16(&s_w[buf * TILE_O * TILE_K + dst], gw + r * in_features + ch * 8);
            }
        } else {
            for (int i = tid; i < TILE_B * TILE_K; i += BLOCK) {
                const int r = i / TILE_K;
                const int col = i % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 512 + (r >> 3) * 64;
                const size_t gb = b0 + static_cast<size_t>(r);
                const size_t gk = k0 + static_cast<size_t>(col);
                s_in[buf * TILE_B * TILE_K + dst] =
                    (gb < batch_size && gk < in_features)
                        ? to_wmma_bits(in[gb * in_features + gk])
                        : 0;
            }
            for (int i = tid; i < TILE_O * TILE_K; i += BLOCK) {
                const int r = i / TILE_K;
                const int col = i % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 512 + (r >> 3) * 64;
                const size_t go = o0 + static_cast<size_t>(r);
                const size_t gk = k0 + static_cast<size_t>(col);
                s_w[buf * TILE_O * TILE_K + dst] =
                    (go < out_features && gk < in_features)
                        ? to_wmma_bits(weight[go * in_features + gk])
                        : 0;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1)
                wgmma_wait();
            load_tile(nxt, kt + 1);
        }
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        wgmma_fence();
        uint64_t da = wgmma_desc(
            reinterpret_cast<const W *>(s_in + cur * TILE_B * TILE_K), TILE_B);
        uint64_t db = wgmma_desc(
            reinterpret_cast<const W *>(s_w + cur * TILE_O * TILE_K), TILE_O);
#pragma unroll
        for (int kk = 0; kk < TILE_K / 16; ++kk) {
            wgmma_mma64<IS_BF16>(acc, da, db);
            da += TILE_B * 2;
            db += TILE_O * 2;
        }
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][0];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb0 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][1];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb0 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][4];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb0 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][5];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb0 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
        if (gb1 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][2];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb1 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][3];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb1 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][6];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb1 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][7];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb1 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

// 双 warpgroup 变体:一个 block 覆盖 128 个 batch 行 × 128 个输出列,
// 两个 warpgroup 各算一个 64x128 M-tile,共享同一个 B tile,减少一半 weight 流量。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads * 2, 1) linear_wgmma2_kernel(
    T *out, const T *in, const T *weight, const T *bias,
    size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_B = kWG_TileB * 2; // 128
    constexpr int TILE_O = kWG_TileO;     // 128
    constexpr int TILE_K = kWG_TileK;     // 128
    constexpr int BLOCK = kWG_Threads * 2;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *sA = smem;                                  // [2 buf][2 tile][64*K]
    uint16_t *sB = smem + 2 * 2 * kWG_TileB * TILE_K;     // [2 buf][128*K]

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;
    const int lane = ltid & 31;
    const int warp = ltid >> 5;

    const size_t o_tiles = (out_features + TILE_O - 1) / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;
    const bool b_full = b0 + TILE_B <= batch_size;
    const bool o_full = o0 + TILE_O <= out_features;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = (in_features + TILE_K - 1) / TILE_K;

    auto load_tile = [&](int buf, size_t kt) {
        const size_t k0 = kt * TILE_K;
        const bool interior = b_full && o_full && k0 + TILE_K <= in_features;
        if (interior) {
            const uint16_t *gi =
                reinterpret_cast<const uint16_t *>(in) + b0 * in_features + k0;
            const uint16_t *gw =
                reinterpret_cast<const uint16_t *>(weight) + o0 * in_features + k0;
#pragma unroll
            for (int c = tid; c < 2 * kWG_TileB * (TILE_K / 8); c += BLOCK) {
                const int tile = c / (kWG_TileB * (TILE_K / 8));
                const int rem = c % (kWG_TileB * (TILE_K / 8));
                const int r = rem / (TILE_K / 8);
                const int ch = rem % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 512 + (r >> 3) * 64;
                cp_async16(&sA[(buf * 2 + tile) * kWG_TileB * TILE_K + dst],
                           gi + (static_cast<size_t>(tile) * kWG_TileB + r) * in_features + ch * 8);
            }
#pragma unroll
            for (int c = tid; c < TILE_O * (TILE_K / 8); c += BLOCK) {
                const int r = c / (TILE_K / 8);
                const int ch = c % (TILE_K / 8);
                const int dst = (r & 7) * 8 + ch * 1024 + (r >> 3) * 64;
                cp_async16(&sB[buf * TILE_O * TILE_K + dst],
                           gw + r * in_features + ch * 8);
            }
        } else {
            for (int i = tid; i < 2 * kWG_TileB * TILE_K; i += BLOCK) {
                const int tile = i / (kWG_TileB * TILE_K);
                const int rem = i % (kWG_TileB * TILE_K);
                const int r = rem / TILE_K;
                const int col = rem % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 512 + (r >> 3) * 64;
                const size_t gb = b0 + static_cast<size_t>(tile) * kWG_TileB + r;
                const size_t gk = k0 + static_cast<size_t>(col);
                sA[(buf * 2 + tile) * kWG_TileB * TILE_K + dst] =
                    (gb < batch_size && gk < in_features)
                        ? to_wmma_bits(in[gb * in_features + gk])
                        : 0;
            }
            for (int i = tid; i < TILE_O * TILE_K; i += BLOCK) {
                const int r = i / TILE_K;
                const int col = i % TILE_K;
                const int dst = (r & 7) * 8 + (col & 7) + (col >> 3) * 1024 + (r >> 3) * 64;
                const size_t go = o0 + static_cast<size_t>(r);
                const size_t gk = k0 + static_cast<size_t>(col);
                sB[buf * TILE_O * TILE_K + dst] =
                    (go < out_features && gk < in_features)
                        ? to_wmma_bits(weight[go * in_features + gk])
                        : 0;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1) {
                wgmma_wait(); // 本 warpgroup 的上一轮 WGMMA 完成
                __syncthreads(); // 两个 warpgroup 都完成后再覆写 B
            }
            load_tile(nxt, kt + 1);
        }
        if (has_next)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        wgmma_fence();
        uint64_t da = wgmma_desc(
            reinterpret_cast<const W *>(sA + (cur * 2 + wg) * kWG_TileB * TILE_K),
            kWG_TileB);
        uint64_t db = wgmma_desc(
            reinterpret_cast<const W *>(sB + cur * TILE_O * TILE_K), TILE_O);
#pragma unroll
        for (int kk = 0; kk < TILE_K / 16; ++kk) {
            wgmma_mma128<IS_BF16>(acc, da, db);
            da += kWG_TileB * 2;
            db += TILE_O * 2;
        }
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
    const size_t wg_b0 = b0 + static_cast<size_t>(wg) * kWG_TileB;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = wg_b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][0];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb0 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][1];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb0 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][4];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb0 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][5];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb0 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
        if (gb1 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][2];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb1 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][3];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb1 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][6];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb1 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][7];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb1 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

// TMA 版本:host 侧预编码 CUtensorMap,TMA 直接以 128B swizzle 布局写入 smem,
// 免去逐 16B 的 LDGSTS 与手工交错地址计算。仅用于尺寸可整除的 tile。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads, 2) linear_wgmma_tma_kernel(
    T *out, const CUtensorMap *map_a, const CUtensorMap *map_b,
    const T *bias, size_t batch_size, size_t in_features,
    size_t out_features) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    namespace cde = cuda::device::experimental;

    constexpr int TILE_B = kWG_TileB;
    constexpr int TILE_O = kWG_TileO;
    constexpr int TILE_K = 64;
    constexpr int NBUF = 2;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *sA = smem;                              // [2][64*64]
    uint16_t *sB = smem + NBUF * TILE_B * TILE_K;     // [2][128*64]

    __shared__ barrier bar[NBUF];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t o_tiles = out_features / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;

    if (tid == 0) {
        for (int i = 0; i < NBUF; ++i)
            init(&bar[i], blockDim.x + 1);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = in_features / 64;

    auto issue_load = [&](int buf, size_t kt) {
        if (tid == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sA + buf * TILE_B * TILE_K, map_a, kt * 64, b0, bar[buf]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sB + buf * TILE_O * TILE_K, map_b, kt * 64, o0, bar[buf]);
            (void)cuda::device::barrier_arrive_tx(
                bar[buf], 1, (TILE_B + TILE_O) * 64 * sizeof(uint16_t));
        }
    };
    auto wait_load = [&](int buf) {
        barrier::arrival_token tok = bar[buf].arrive();
        bar[buf].wait(std::move(tok));
    };

    issue_load(0, 0);
    wait_load(0);
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1)
                wgmma_wait();
            issue_load(nxt, kt + 1);
        }
        if (kt > 0) {
            wait_load(cur);
        }

        wgmma_fence();
        uint64_t da = wgmma_swizzle_desc(sA + cur * TILE_B * TILE_K);
        uint64_t db = wgmma_swizzle_desc(sB + cur * TILE_O * TILE_K);
        constexpr int kOffA[4] = {0, 2, 4, 6};
        constexpr int kOffB[4] = {0, 2, 4, 6};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            wgmma_mma128<IS_BF16>(acc, da + kOffA[kk], db + kOffB[kk]);
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][0];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb0 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][1];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb0 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][4];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb0 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][5];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb0 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
        if (gb1 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][2];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb1 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][3];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb1 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][6];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb1 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][7];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb1 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

// TMA + 64x64 tile:更小 N 换更高 block 占用(4+ blocks/SM)。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads, 5) linear_wgmma_tma64_kernel(
    T *out, const CUtensorMap *map_a, const CUtensorMap *map_b,
    const T *bias, size_t batch_size, size_t in_features,
    size_t out_features) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    namespace cde = cuda::device::experimental;

    constexpr int TILE_B = kWG_TileB;
    constexpr int TILE_O = 64;
    constexpr int TILE_K = 64;
    constexpr int NBUF = 2;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *sA = smem;
    uint16_t *sB = smem + NBUF * TILE_B * TILE_K;

    __shared__ barrier bar[NBUF];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t o_tiles = out_features / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;

    if (tid == 0) {
        for (int i = 0; i < NBUF; ++i)
            init(&bar[i], blockDim.x + 1);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = in_features / 64;

    auto issue_load = [&](int buf, size_t kt) {
        if (tid == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sA + buf * TILE_B * TILE_K, map_a, kt * 64, b0, bar[buf]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sB + buf * TILE_O * TILE_K, map_b, kt * 64, o0, bar[buf]);
            (void)cuda::device::barrier_arrive_tx(
                bar[buf], 1, (TILE_B + TILE_O) * 64 * sizeof(uint16_t));
        }
    };
    auto wait_load = [&](int buf) {
        barrier::arrival_token tok = bar[buf].arrive();
        bar[buf].wait(std::move(tok));
    };

    issue_load(0, 0);
    wait_load(0);
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1)
                wgmma_wait();
            issue_load(nxt, kt + 1);
        }
        if (kt > 0) {
            wait_load(cur);
        }

        wgmma_fence();
        uint64_t da = wgmma_swizzle_desc(sA + cur * TILE_B * TILE_K);
        uint64_t db = wgmma_swizzle_desc(sB + cur * TILE_O * TILE_K);
        constexpr int kOff[4] = {0, 2, 4, 6};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            wgmma_mma64<IS_BF16>(acc, da + kOff[kk], db + kOff[kk]);
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 + 1 < out_features)
                store_out_pair(out, gb0 * out_features + go0, acc[w][0],
                               acc[w][1], bias, go0);
            if (go1 + 1 < out_features)
                store_out_pair(out, gb0 * out_features + go1, acc[w][4],
                               acc[w][5], bias, go1);
        }
        if (gb1 < batch_size) {
            if (go0 + 1 < out_features)
                store_out_pair(out, gb1 * out_features + go0, acc[w][2],
                               acc[w][3], bias, go0);
            if (go1 + 1 < out_features)
                store_out_pair(out, gb1 * out_features + go1, acc[w][6],
                               acc[w][7], bias, go1);
        }
    }
}

// TMA + 32x64 tile:最高 block 占用(8+ blocks/SM),适合小 batch/输出。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads, 8) linear_wgmma_tma32_kernel(
    T *out, const CUtensorMap *map_a, const CUtensorMap *map_b,
    const T *bias, size_t batch_size, size_t in_features,
    size_t out_features) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    namespace cde = cuda::device::experimental;

    constexpr int TILE_B = kWG_TileB;
    constexpr int TILE_O = 32;
    constexpr int TILE_K = 64;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *sA = smem;
    uint16_t *sB = smem + 2 * TILE_B * TILE_K;

    __shared__ barrier bar[2];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t o_tiles = out_features / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;

    if (tid == 0) {
        init(&bar[0], blockDim.x + 1);
        init(&bar[1], blockDim.x + 1);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    float acc[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = in_features / 64;

    auto issue_load = [&](int buf, size_t kt) {
        if (tid == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sA + buf * TILE_B * TILE_K, map_a, kt * 64, b0, bar[buf]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sB + buf * TILE_O * TILE_K, map_b, kt * 64, o0, bar[buf]);
            (void)cuda::device::barrier_arrive_tx(
                bar[buf], 1, (TILE_B + TILE_O) * 64 * sizeof(uint16_t));
        }
    };
    auto wait_load = [&](int buf) {
        barrier::arrival_token tok = bar[buf].arrive();
        bar[buf].wait(std::move(tok));
    };

    issue_load(0, 0);
    wait_load(0);
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1)
                wgmma_wait();
            issue_load(nxt, kt + 1);
        }
        if (kt > 0)
            wait_load(cur);

        wgmma_fence();
        uint64_t da = wgmma_swizzle_desc(sA + cur * TILE_B * TILE_K);
        uint64_t db = wgmma_swizzle_desc(sB + cur * TILE_O * TILE_K);
        constexpr int kOff[4] = {0, 2, 4, 6};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            wgmma_mma32<IS_BF16>(acc, da + kOff[kk], db + kOff[kk]);
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][0];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb0 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][1];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb0 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][4];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb0 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][5];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb0 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
        if (gb1 < batch_size) {
            if (go0 < out_features) {
                float v = acc[w][2];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0]);
                out[gb1 * out_features + go0] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go0 + 1 < out_features) {
                float v = acc[w][3];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go0 + 1]);
                out[gb1 * out_features + go0 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 < out_features) {
                float v = acc[w][6];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1]);
                out[gb1 * out_features + go1] = llaisys::ops::nvidia::from_float<T>(v);
            }
            if (go1 + 1 < out_features) {
                float v = acc[w][7];
                if (bias) v += llaisys::ops::nvidia::to_float(bias[go1 + 1]);
                out[gb1 * out_features + go1 + 1] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

// TMA + 双 M-tile 32 列:一个 256 线程 block 覆盖 128 batch 行 × 32 输出列,
// 两个 warpgroup 共享 B tile,把活跃 warp 数推到 ~40/SM。
template <typename T, typename W, bool IS_BF16>
__global__ void __launch_bounds__(kWG_Threads * 2, 5) linear_wgmma_tma32_2m_kernel(
    T *out, const CUtensorMap *map_a, const CUtensorMap *map_b,
    const T *bias, size_t batch_size, size_t in_features,
    size_t out_features) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    namespace cde = cuda::device::experimental;

    constexpr int TILE_B = kWG_TileB * 2; // 128
    constexpr int TILE_O = 32;
    constexpr int TILE_K = 64;

    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t *sA = smem;                              // [2 buf][2 tile][64*64]
    uint16_t *sB = smem + 2 * TILE_B * TILE_K;        // [2 buf][32*64]

    __shared__ barrier bar[2];

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;
    const int lane = ltid & 31;
    const int warp = ltid >> 5;

    const size_t o_tiles = out_features / TILE_O;
    const size_t bt = blockIdx.x / o_tiles;
    const size_t ot = blockIdx.x % o_tiles;
    const size_t b0 = bt * TILE_B;
    const size_t o0 = ot * TILE_O;

    if (tid == 0) {
        init(&bar[0], blockDim.x + 1);
        init(&bar[1], blockDim.x + 1);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    float acc[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    const size_t k_tiles = in_features / 64;

    auto issue_load = [&](int buf, size_t kt) {
        if (tid == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sA + buf * TILE_B * TILE_K, map_a, kt * 64, b0, bar[buf]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sA + buf * TILE_B * TILE_K + kWG_TileB * TILE_K, map_a,
                kt * 64, b0 + kWG_TileB, bar[buf]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                sB + buf * TILE_O * TILE_K, map_b, kt * 64, o0, bar[buf]);
            (void)cuda::device::barrier_arrive_tx(
                bar[buf], 1,
                (2 * kWG_TileB + TILE_O) * 64 * sizeof(uint16_t));
        }
    };
    auto wait_load = [&](int buf) {
        barrier::arrival_token tok = bar[buf].arrive();
        bar[buf].wait(std::move(tok));
    };

    issue_load(0, 0);
    wait_load(0);
    __syncthreads();

    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool has_next = kt + 1 < k_tiles;
        if (has_next) {
            if (kt >= 1) {
                wgmma_wait();
                __syncthreads(); // 两个 warpgroup 都完成后才能覆写共享 B
            }
            issue_load(nxt, kt + 1);
        }
        if (kt > 0)
            wait_load(cur);

        wgmma_fence();
        uint64_t da = wgmma_swizzle_desc(
            sA + cur * TILE_B * TILE_K + wg * kWG_TileB * TILE_K);
        uint64_t db = wgmma_swizzle_desc(sB + cur * TILE_O * TILE_K);
        constexpr int kOff[4] = {0, 2, 4, 6};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            wgmma_mma32<IS_BF16>(acc, da + kOff[kk], db + kOff[kk]);
        wgmma_commit();
    }
    wgmma_wait();

    const int row = warp * 16 + lane / 4;
    const size_t wg_b0 = b0 + static_cast<size_t>(wg) * kWG_TileB;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int col0 = 16 * w + 2 * (lane % 4);
        const size_t gb0 = wg_b0 + static_cast<size_t>(row);
        const size_t gb1 = gb0 + 8;
        const size_t go0 = o0 + static_cast<size_t>(col0);
        const size_t go1 = go0 + 8;
        if (gb0 < batch_size) {
            if (go0 + 1 < out_features)
                store_out_pair(out, gb0 * out_features + go0, acc[w][0],
                               acc[w][1], bias, go0);
            if (go1 + 1 < out_features)
                store_out_pair(out, gb0 * out_features + go1, acc[w][4],
                               acc[w][5], bias, go1);
        }
        if (gb1 < batch_size) {
            if (go0 + 1 < out_features)
                store_out_pair(out, gb1 * out_features + go0, acc[w][2],
                               acc[w][3], bias, go0);
            if (go1 + 1 < out_features)
                store_out_pair(out, gb1 * out_features + go1, acc[w][6],
                               acc[w][7], bias, go1);
        }
    }
}

// f32 -> bf16 hi/lo 拆分,用于 3 次 BF16 张量核 GEMM 近似 f32 乘加
__global__ void split_f32_to_bf16_kernel(const float *src,
                                         llaisys::bf16_t *hi,
                                         llaisys::bf16_t *lo, size_t n) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        const float v = src[i];
        const llaisys::bf16_t h =
            llaisys::ops::nvidia::from_float<llaisys::bf16_t>(v);
        const float hr = llaisys::ops::nvidia::to_float(h);
        hi[i] = h;
        lo[i] = llaisys::ops::nvidia::from_float<llaisys::bf16_t>(v - hr);
    }
}

__global__ void add3_f32_kernel(float *out, const float *p0, const float *p1,
                                const float *p2, const float *bias,
                                size_t n, size_t out_features) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        float v = p0[i] + p1[i] + p2[i];
        if (bias)
            v += bias[i % out_features];
        out[i] = v;
    }
}

namespace llaisys::ops::nvidia {

struct TmaLinearMaps {
    const void *in = nullptr;
    const void *weight = nullptr;
    size_t batch_size = 0;
    size_t in_features = 0;
    size_t out_features = 0;
    int tile_o = 0;
    llaisysDataType_t type = LLAISYS_DTYPE_F32;
    CUtensorMap *d_a = nullptr;
    CUtensorMap *d_b = nullptr;
};

bool encode_linear_maps(TmaLinearMaps &c, const void *in, const void *weight,
                        size_t batch_size, size_t in_features,
                        size_t out_features, int tile_o,
                        llaisysDataType_t type) {
    if (c.d_a && c.in == in && c.weight == weight &&
        c.batch_size == batch_size && c.in_features == in_features &&
        c.out_features == out_features && c.tile_o == tile_o &&
        c.type == type)
        return true;
    if (c.d_a) {
        cudaFree(c.d_a);
        cudaFree(c.d_b);
        c.d_a = nullptr;
        c.d_b = nullptr;
    }
    if (cudaMalloc(&c.d_a, sizeof(CUtensorMap)) != cudaSuccess ||
        cudaMalloc(&c.d_b, sizeof(CUtensorMap)) != cudaSuccess) {
        c.d_a = nullptr;
        c.d_b = nullptr;
        return false;
    }
    const CUtensorMapDataType dt =
        type == LLAISYS_DTYPE_F16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16
                                  : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    CUtensorMap ha{}, hb{};
    const uint64_t gshape_a[5] = {in_features, batch_size, 1, 1, 1};
    const uint64_t gstride_a[5] = {in_features * 2, 0, 0, 0, 0};
    const uint32_t bshape_a[5] = {64, kWG_TileB, 1, 1, 1};
    const uint32_t bstride_a[5] = {1, 1, 1, 1, 1};
    const uint64_t gshape_b[5] = {in_features, out_features, 1, 1, 1};
    const uint64_t gstride_b[5] = {in_features * 2, 0, 0, 0, 0};
    const uint32_t bshape_b[5] = {64, static_cast<uint32_t>(tile_o), 1, 1, 1};
    const uint32_t bstride_b[5] = {1, 1, 1, 1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &ha, dt, 2, const_cast<void *>(in), gshape_a, gstride_a, bshape_a,
        bstride_a, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r == CUDA_SUCCESS)
        r = cuTensorMapEncodeTiled(
            &hb, dt, 2, const_cast<void *>(weight), gshape_b, gstride_b,
            bshape_b, bstride_b, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS ||
        cudaMemcpy(c.d_a, &ha, sizeof(CUtensorMap), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(c.d_b, &hb, sizeof(CUtensorMap), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        cudaFree(c.d_a);
        cudaFree(c.d_b);
        c.d_a = nullptr;
        c.d_b = nullptr;
        return false;
    }
    c.in = in;
    c.weight = weight;
    c.batch_size = batch_size;
    c.in_features = in_features;
    c.out_features = out_features;
    c.tile_o = tile_o;
    c.type = type;
    return true;
}

template <typename T, typename W, bool IS_BF16>
bool launch_wgmma_tma_linear(T *out, const T *in, const T *weight,
                             const T *bias, size_t batch_size,
                             size_t in_features, size_t out_features) {
    static TmaLinearMaps maps;
    if (!encode_linear_maps(maps, in, weight, batch_size, in_features,
                            out_features, kWG_TileO,
                            IS_BF16 ? LLAISYS_DTYPE_BF16
                                    : LLAISYS_DTYPE_F16))
        return false;
    constexpr size_t kSmem =
        2 * (kWG_TileB + kWG_TileO) * 64 * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma_tma_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = (batch_size / kWG_TileB) * (out_features / kWG_TileO);
    linear_wgmma_tma_kernel<T, W, IS_BF16>
        <<<grid, kWG_Threads, kSmem>>>(out, maps.d_a, maps.d_b, bias,
                                       batch_size, in_features, out_features);
    return true;
}

template <typename T, typename W, bool IS_BF16>
bool launch_wgmma_tma64_linear(T *out, const T *in, const T *weight,
                               const T *bias, size_t batch_size,
                               size_t in_features, size_t out_features) {
    static TmaLinearMaps maps;
    if (!encode_linear_maps(maps, in, weight, batch_size, in_features,
                            out_features, 64,
                            IS_BF16 ? LLAISYS_DTYPE_BF16
                                    : LLAISYS_DTYPE_F16))
        return false;
    constexpr size_t kSmem =
        2 * (kWG_TileB + 64) * 64 * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma_tma64_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = (batch_size / kWG_TileB) * (out_features / 64);
    linear_wgmma_tma64_kernel<T, W, IS_BF16>
        <<<grid, kWG_Threads, kSmem>>>(out, maps.d_a, maps.d_b, bias,
                                       batch_size, in_features, out_features);
    return true;
}

template <typename T, typename W, bool IS_BF16>
bool launch_wgmma_tma32_linear(T *out, const T *in, const T *weight,
                               const T *bias, size_t batch_size,
                               size_t in_features, size_t out_features) {
    static TmaLinearMaps maps;
    if (!encode_linear_maps(maps, in, weight, batch_size, in_features,
                            out_features, 32,
                            IS_BF16 ? LLAISYS_DTYPE_BF16
                                    : LLAISYS_DTYPE_F16))
        return false;
    constexpr size_t kSmem =
        2 * (kWG_TileB + 32) * 64 * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma_tma32_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = (batch_size / kWG_TileB) * (out_features / 32);
    linear_wgmma_tma32_kernel<T, W, IS_BF16>
        <<<grid, kWG_Threads, kSmem>>>(out, maps.d_a, maps.d_b, bias,
                                       batch_size, in_features, out_features);
    return true;
}

template <typename TO, typename TI, typename W, bool IS_BF16, int SLOT = 0>
bool launch_wgmma_tma32_2m_linear(TO *out, const TI *in, const TI *weight,
                                  const TO *bias, size_t batch_size,
                                  size_t in_features, size_t out_features) {
    static TmaLinearMaps maps;
    if (!encode_linear_maps(maps, in, weight, batch_size, in_features,
                            out_features, 32,
                            IS_BF16 ? LLAISYS_DTYPE_BF16
                                    : LLAISYS_DTYPE_F16))
        return false;
    constexpr size_t kSmem =
        2 * (2 * kWG_TileB + 32) * 64 * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma_tma32_2m_kernel<TO, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = (batch_size / (2 * kWG_TileB)) * (out_features / 32);
    linear_wgmma_tma32_2m_kernel<TO, W, IS_BF16>
        <<<grid, kWG_Threads * 2, kSmem>>>(out, maps.d_a, maps.d_b, bias,
                                           batch_size, in_features,
                                           out_features);
    return true;
}

template <typename T, typename W, bool IS_BF16>
void launch_wgmma_linear(T *out, const T *in, const T *weight, const T *bias,
                         size_t batch_size, size_t in_features,
                         size_t out_features) {
    constexpr size_t kSmem =
        2 * (kWG_TileB + kWG_TileO) * kWG_TileK * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = ((batch_size + kWG_TileB - 1) / kWG_TileB) *
                        ((out_features + kWG_TileO - 1) / kWG_TileO);
    linear_wgmma_kernel<T, W, IS_BF16><<<grid, kWG_Threads, kSmem>>>(
        out, in, weight, bias, batch_size, in_features, out_features);
}

template <typename T, typename W, bool IS_BF16>
void launch_wgmma64_linear(T *out, const T *in, const T *weight, const T *bias,
                           size_t batch_size, size_t in_features,
                           size_t out_features) {
    constexpr size_t kSmem =
        2 * (kWG_TileB + 64) * kWG_TileK * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma64_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = ((batch_size + kWG_TileB - 1) / kWG_TileB) *
                        ((out_features + 63) / 64);
    linear_wgmma64_kernel<T, W, IS_BF16><<<grid, kWG_Threads, kSmem>>>(
        out, in, weight, bias, batch_size, in_features, out_features);
}

template <typename T, typename W, bool IS_BF16>
void launch_wgmma2_linear(T *out, const T *in, const T *weight, const T *bias,
                          size_t batch_size, size_t in_features,
                          size_t out_features) {
    constexpr size_t kSmem =
        2 * (2 * kWG_TileB + kWG_TileO) * kWG_TileK * sizeof(uint16_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            linear_wgmma2_kernel<T, W, IS_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        configured = true;
    }
    const size_t grid = ((batch_size + 2 * kWG_TileB - 1) / (2 * kWG_TileB)) *
                        ((out_features + kWG_TileO - 1) / kWG_TileO);
    linear_wgmma2_kernel<T, W, IS_BF16><<<grid, kWG_Threads * 2, kSmem>>>(
        out, in, weight, bias, batch_size, in_features, out_features);
}

// f32 linear:用 3 次 BF16 张量核 GEMM(AhBh + AhBl + AlBh)近似 f32 乘加。
// 精度:丢弃 Al*Bl ~ 2^-18 相对误差,满足 1e-5 容差。
bool launch_linear_f32_split(float *out, const float *in, const float *weight,
                             const float *bias, size_t batch_size,
                             size_t in_features, size_t out_features) {
    static llaisys::bf16_t *d_ih = nullptr, *d_il = nullptr;
    static llaisys::bf16_t *d_wh = nullptr, *d_wl = nullptr;
    static float *d_p0 = nullptr, *d_p1 = nullptr, *d_p2 = nullptr;
    static size_t cap_bytes = 0;

    const size_t n_in = batch_size * in_features;
    const size_t n_w = out_features * in_features;
    const size_t n_out = batch_size * out_features;
    const size_t need =
        n_in * 2 * sizeof(llaisys::bf16_t) +
        n_w * 2 * sizeof(llaisys::bf16_t) + n_out * 3 * sizeof(float);
    if (need > cap_bytes) {
        if (d_ih) {
            cudaFree(d_ih);
            cudaFree(d_il);
            cudaFree(d_wh);
            cudaFree(d_wl);
            cudaFree(d_p0);
            cudaFree(d_p1);
            cudaFree(d_p2);
        }
        if (cudaMalloc(&d_ih, n_in * sizeof(llaisys::bf16_t)) != cudaSuccess ||
            cudaMalloc(&d_il, n_in * sizeof(llaisys::bf16_t)) != cudaSuccess ||
            cudaMalloc(&d_wh, n_w * sizeof(llaisys::bf16_t)) != cudaSuccess ||
            cudaMalloc(&d_wl, n_w * sizeof(llaisys::bf16_t)) != cudaSuccess ||
            cudaMalloc(&d_p0, n_out * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_p1, n_out * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_p2, n_out * sizeof(float)) != cudaSuccess) {
            return false;
        }
        cap_bytes = need;
    }

    constexpr int kThreads = 256;
    split_f32_to_bf16_kernel<<<(n_in + kThreads - 1) / kThreads, kThreads>>>(
        in, d_ih, d_il, n_in);
    split_f32_to_bf16_kernel<<<(n_w + kThreads - 1) / kThreads, kThreads>>>(
        weight, d_wh, d_wl, n_w);

    launch_wgmma_tma32_2m_linear<float, llaisys::bf16_t, __nv_bfloat16, true, 0>(
        d_p0, d_ih, d_wh, nullptr, batch_size, in_features, out_features);
    launch_wgmma_tma32_2m_linear<float, llaisys::bf16_t, __nv_bfloat16, true, 1>(
        d_p1, d_ih, d_wl, nullptr, batch_size, in_features, out_features);
    launch_wgmma_tma32_2m_linear<float, llaisys::bf16_t, __nv_bfloat16, true, 2>(
        d_p2, d_il, d_wh, nullptr, batch_size, in_features, out_features);

    add3_f32_kernel<<<(n_out + kThreads - 1) / kThreads, kThreads>>>(
        out, d_p0, d_p1, d_p2, bias, n_out, out_features);
    return true;
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t batch_size,
            size_t in_features, size_t out_features) {
    const size_t block = (kTileM / kRM) * (kTileB / kRB); // 16 × 8 = 128
    const size_t m_tiles = (out_features + kTileM - 1) / kTileM;
    const size_t b_tiles = (batch_size + kTileB - 1) / kTileB;
    const size_t grid = b_tiles * m_tiles;
    if (grid == 0)
        return; // 空矩阵:跳过 launch
    switch (type) {
    case LLAISYS_DTYPE_F32:
        if (batch_size % 128 == 0 && out_features % 32 == 0 &&
            in_features % 64 == 0 &&
            batch_size * in_features >= (1u << 20) &&
            out_features * in_features >= (1u << 24) &&
            launch_linear_f32_split(
                reinterpret_cast<float *>(out),
                reinterpret_cast<const float *>(in),
                reinterpret_cast<const float *>(weight),
                reinterpret_cast<const float *>(bias), batch_size,
                in_features, out_features))
            return;
        {
            constexpr size_t kSmem =
                2 * kTileM * kF32Stride * sizeof(float) +
                2 * kTileB * kTileN * sizeof(float);
            static bool configured = false;
            if (!configured) {
                cudaFuncSetAttribute(
                    linear_kernel<float>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
                configured = true;
            }
            linear_kernel<float><<<grid, block, kSmem>>>(
                reinterpret_cast<float *>(out),
                reinterpret_cast<const float *>(in),
                reinterpret_cast<const float *>(weight),
                reinterpret_cast<const float *>(bias), batch_size,
                in_features, out_features);
        }
        return;
    case LLAISYS_DTYPE_BF16:
        if (batch_size < 64) {
            const size_t gemv_grid =
                batch_size * ((out_features + 127) / 128);
            constexpr size_t gemv_smem =
                2 * 128 * 72 * sizeof(uint16_t) + 2 * 64 * sizeof(uint16_t);
            static bool gemv_cfg = false;
            if (!gemv_cfg) {
                cudaFuncSetAttribute(
                    linear_gemv_kernel<llaisys::bf16_t, __nv_bfloat16>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, gemv_smem);
                gemv_cfg = true;
            }
            linear_gemv_kernel<llaisys::bf16_t, __nv_bfloat16>
                <<<gemv_grid, 128, gemv_smem>>>(
                    reinterpret_cast<llaisys::bf16_t *>(out),
                    reinterpret_cast<const llaisys::bf16_t *>(in),
                    reinterpret_cast<const llaisys::bf16_t *>(weight),
                    reinterpret_cast<const llaisys::bf16_t *>(bias),
                    in_features, out_features);
            return;
        }
        if (batch_size % (2 * kWG_TileB) == 0 && out_features % 32 == 0 &&
            in_features % 64 == 0 &&
            launch_wgmma_tma32_2m_linear<llaisys::bf16_t, llaisys::bf16_t,
                                         __nv_bfloat16, true>(
                reinterpret_cast<llaisys::bf16_t *>(out),
                reinterpret_cast<const llaisys::bf16_t *>(in),
                reinterpret_cast<const llaisys::bf16_t *>(weight),
                reinterpret_cast<const llaisys::bf16_t *>(bias), batch_size,
                in_features, out_features))
            return;
        if (batch_size % kWG_TileB == 0 && out_features % 64 == 0 &&
            in_features % 64 == 0 &&
            launch_wgmma_tma64_linear<llaisys::bf16_t, __nv_bfloat16, true>(
                reinterpret_cast<llaisys::bf16_t *>(out),
                reinterpret_cast<const llaisys::bf16_t *>(in),
                reinterpret_cast<const llaisys::bf16_t *>(weight),
                reinterpret_cast<const llaisys::bf16_t *>(bias), batch_size,
                in_features, out_features))
            return;
        launch_wgmma_linear<llaisys::bf16_t, __nv_bfloat16, true>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias), batch_size,
            in_features, out_features);
        return;
    case LLAISYS_DTYPE_F16:
        if (batch_size < 64) {
            const size_t gemv_grid =
                batch_size * ((out_features + 127) / 128);
            constexpr size_t gemv_smem =
                2 * 128 * 72 * sizeof(uint16_t) + 2 * 64 * sizeof(uint16_t);
            static bool gemv_cfg = false;
            if (!gemv_cfg) {
                cudaFuncSetAttribute(
                    linear_gemv_kernel<llaisys::fp16_t, __half>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, gemv_smem);
                gemv_cfg = true;
            }
            linear_gemv_kernel<llaisys::fp16_t, __half>
                <<<gemv_grid, 128, gemv_smem>>>(
                reinterpret_cast<llaisys::fp16_t *>(out),
                reinterpret_cast<const llaisys::fp16_t *>(in),
                reinterpret_cast<const llaisys::fp16_t *>(weight),
                reinterpret_cast<const llaisys::fp16_t *>(bias),
                in_features, out_features);
            return;
        }
        if (batch_size % (2 * kWG_TileB) == 0 && out_features % 32 == 0 &&
            in_features % 64 == 0 &&
            launch_wgmma_tma32_2m_linear<llaisys::fp16_t, llaisys::fp16_t,
                                         __half, false>(
                reinterpret_cast<llaisys::fp16_t *>(out),
                reinterpret_cast<const llaisys::fp16_t *>(in),
                reinterpret_cast<const llaisys::fp16_t *>(weight),
                reinterpret_cast<const llaisys::fp16_t *>(bias), batch_size,
                in_features, out_features))
            return;
        if (batch_size % kWG_TileB == 0 && out_features % 64 == 0 &&
            in_features % 64 == 0 &&
            launch_wgmma_tma64_linear<llaisys::fp16_t, __half, false>(
                reinterpret_cast<llaisys::fp16_t *>(out),
                reinterpret_cast<const llaisys::fp16_t *>(in),
                reinterpret_cast<const llaisys::fp16_t *>(weight),
                reinterpret_cast<const llaisys::fp16_t *>(bias), batch_size,
                in_features, out_features))
            return;
        launch_wgmma_linear<llaisys::fp16_t, __half, false>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias), batch_size,
            in_features, out_features);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
