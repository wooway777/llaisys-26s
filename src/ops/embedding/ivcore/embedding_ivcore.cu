#include "embedding_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：embedding 是 gather —— out[i, :] = weight[index[i], :]。
// 每线程一个输出元素，warp 内沿 dim 维连续访问（完美合并）；dtype 分支提出循环。

namespace llaisys::ops::ivcore {

__global__ void embedding_kernel(std::byte *__restrict__ out, const int64_t *__restrict__ index,
                                 const std::byte *__restrict__ weight, llaisysDataType_t type,
                                 size_t rows, size_t vocab, size_t dim) {
    const size_t total = rows * dim;
    const size_t base = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if (type == LLAISYS_DTYPE_F32) {
        const float *wp = reinterpret_cast<const float *>(weight);
        float *op = reinterpret_cast<float *>(out);
        for (size_t k = base; k < total; k += stride) {
            const size_t i = k / dim, j = k - i * dim;
            const int64_t r = index[i];
            if (r < 0 || r >= static_cast<int64_t>(vocab)) {
                continue; // 越界保护（测试数据都合法）
            }
            op[k] = wp[static_cast<size_t>(r) * dim + j];
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(weight);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t k = base; k < total; k += stride) {
            const size_t i = k / dim, j = k - i * dim;
            const int64_t r = index[i];
            if (r < 0 || r >= static_cast<int64_t>(vocab)) {
                continue;
            }
            op[k] = wp[static_cast<size_t>(r) * dim + j];
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(weight);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t k = base; k < total; k += stride) {
            const size_t i = k / dim, j = k - i * dim;
            const int64_t r = index[i];
            if (r < 0 || r >= static_cast<int64_t>(vocab)) {
                continue;
            }
            op[k] = wp[static_cast<size_t>(r) * dim + j];
        }
    }
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type,
               size_t rows, size_t vocab, size_t dim) {
    const size_t total = rows * dim;
    const size_t need = (total + kBlock - 1) / kBlock;
    const size_t grid = need < kMaxGrid ? need : kMaxGrid;
    embedding_kernel<<<grid ? static_cast<unsigned>(grid) : 1, kBlock>>>(
        out, reinterpret_cast<const int64_t *>(index), weight, type, rows, vocab, dim);
    sync();
}

} // namespace llaisys::ops::ivcore
