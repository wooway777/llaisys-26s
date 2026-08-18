#include "linear_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：分块 GEMM（共享内存 + 寄存器分块）。
//   out[m,n] = in[m,k] · weight[n,k]^T + bias[n]；weight 未转置，第 j 行是输出特征 j 的权重。
// 每个块算 kBM×kBN 的输出：256 线程（4 个 64 线程 warp）按 16×16 网格排布，
// 每线程累加 kTM×kTN = 4×4 输出；k 维按 kBK=16 分块，X / W 分块进共享内存复用。
// dtype 经 IO 模板在编译期消除，共享内存里统一存 float（bf16/f16 在装载时转好）。

namespace llaisys::ops::ivcore {

constexpr int kBM = 64;            // 输出行块
constexpr int kBN = 64;            // 输出列块
constexpr int kBK = 16;            // k 分块宽度
constexpr int kTidX = 16, kTidY = 16; // 线程网格 16×16 = 256 = 4 个 64 线程 warp
constexpr int kTM = kBM / kTidY;   // 每线程输出行数：4
constexpr int kTN = kBN / kTidX;   // 每线程输出列数：4

template <typename IO>
__global__ void __launch_bounds__(kTidX * kTidY) linear_kernel(
    std::byte *__restrict__ out, const std::byte *__restrict__ in,
    const std::byte *__restrict__ weight, const std::byte *__restrict__ bias,
    size_t m, size_t k, size_t n) {
    __shared__ float Xs[kBM][kBK + 1]; // +1 避免共享内存 bank 冲突
    __shared__ float Ws[kBK][kBN + 1];
    const int tid = threadIdx.x;
    const int tx = tid % kTidX; // 列方向线程
    const int ty = tid / kTidX; // 行方向线程
    const int r0 = blockIdx.y * kBM;
    const int c0 = blockIdx.x * kBN;

    float acc[kTM][kTN];
#pragma unroll
    for (int i = 0; i < kTM; i++) {
#pragma unroll
        for (int j = 0; j < kTN; j++) {
            acc[i][j] = 0.0f;
        }
    }

    for (int kk = 0; kk < static_cast<int>(k); kk += kBK) {
        // 装载 X 分块（kBM×kBK，每线程 4 个）
#pragma unroll
        for (int l = 0; l < kBM * kBK / (kTidX * kTidY); l++) {
            const int idx = l * (kTidX * kTidY) + tid;
            const int ii = idx / kBK, jj = idx % kBK;
            const int row = r0 + ii;
            Xs[ii][jj] = (row < static_cast<int>(m) && kk + jj < static_cast<int>(k))
                             ? IO::ld(in, (size_t)row * k + kk + jj)
                             : 0.0f;
        }
        // 装载 W 分块（kBK×kBN，每线程 4 个）
#pragma unroll
        for (int l = 0; l < kBK * kBN / (kTidX * kTidY); l++) {
            const int idx = l * (kTidX * kTidY) + tid;
            const int ii = idx / kBN, jj = idx % kBN;
            const int col = c0 + jj;
            Ws[ii][jj] = (col < static_cast<int>(n) && kk + ii < static_cast<int>(k))
                             ? IO::ld(weight, (size_t)col * k + kk + ii)
                             : 0.0f;
        }
        __syncthreads();

        // 寄存器分块累加：acc[i][j] += Xs[ty*kTM+i][t] * Ws[t][tx*kTN+j]
#pragma unroll
        for (int t = 0; t < kBK; t++) {
#pragma unroll
            for (int i = 0; i < kTM; i++) {
                const float xv = Xs[ty * kTM + i][t];
#pragma unroll
                for (int j = 0; j < kTN; j++) {
                    acc[i][j] += xv * Ws[t][tx * kTN + j];
                }
            }
        }
        __syncthreads();
    }

    // 写回 + bias
#pragma unroll
    for (int i = 0; i < kTM; i++) {
        const int row = r0 + ty * kTM + i;
        if (row >= static_cast<int>(m)) {
            break;
        }
#pragma unroll
        for (int j = 0; j < kTN; j++) {
            const int col = c0 + tx * kTN + j;
            if (col >= static_cast<int>(n)) {
                continue;
            }
            float v = acc[i][j];
            if (bias != nullptr) {
                v += IO::ld(bias, col);
            }
            IO::st(out, (size_t)row * n + col, v);
        }
    }
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t type, size_t m, size_t k, size_t n) {
    const unsigned grid_x = static_cast<unsigned>((n + kBN - 1) / kBN);
    const unsigned grid_y = static_cast<unsigned>((m + kBM - 1) / kBM);
    const dim3 grid(grid_x, grid_y);
    if (type == LLAISYS_DTYPE_F32) {
        linear_kernel<F32IO><<<grid, kTidX * kTidY>>>(out, in, weight, bias, m, k, n);
    } else if (type == LLAISYS_DTYPE_BF16) {
        linear_kernel<BF16IO><<<grid, kTidX * kTidY>>>(out, in, weight, bias, m, k, n);
    } else {
        linear_kernel<F16IO><<<grid, kTidX * kTidY>>>(out, in, weight, bias, m, k, n);
    }
    sync();
}

} // namespace llaisys::ops::ivcore
