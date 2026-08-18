#include "rearrange_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace llaisys::ops::iluvatar {

// One thread per output element. The output is contiguous (last dim fastest);
// recover the mixed-radix coordinates from the flat output index, then compute
// the strided source byte offset exactly like the CPU odometer loop.
__global__ void rearrange_kernel(std::byte *out, const std::byte *in, int esize,
                                 const size_t *shape, const int64_t *strides, size_t ndim,
                                 size_t total) {
    size_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) {
        return;
    }
    size_t rem = e;
    int64_t in_offset_elems = 0;
    for (size_t d = ndim; d-- > 0;) {
        size_t coord = rem % shape[d];
        rem /= shape[d];
        in_offset_elems += static_cast<int64_t>(coord) * strides[d];
    }
    int64_t in_offset = in_offset_elems * static_cast<int64_t>(esize);
    const std::byte *src = in + in_offset;
    std::byte *dst = out + e * static_cast<size_t>(esize);
    for (int k = 0; k < esize; k++) {
        dst[k] = src[k];
    }
}

void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t type,
               const size_t *shape, const ptrdiff_t *strides, size_t ndim) {
    size_t total = 1;
    for (size_t d = 0; d < ndim; d++) {
        total *= shape[d];
    }
    if (total == 0) {
        return;
    }
    size_t esize = llaisys::utils::dsize(type);

    // Upload shape/strides (host pointers from the dispatcher) to device.
    size_t *d_shape = nullptr;
    int64_t *d_strides = nullptr;
    CHECK_ILUVATAR(cudaMalloc(&d_shape, ndim * sizeof(size_t)));
    CHECK_ILUVATAR(cudaMalloc(&d_strides, ndim * sizeof(int64_t)));
    CHECK_ILUVATAR(cudaMemcpy(d_shape, shape, ndim * sizeof(size_t), cudaMemcpyHostToDevice));
    std::vector<int64_t> strides_i64(ndim);
    for (size_t d = 0; d < ndim; d++) {
        strides_i64[d] = static_cast<int64_t>(strides[d]);
    }
    CHECK_ILUVATAR(cudaMemcpy(d_strides, strides_i64.data(), ndim * sizeof(int64_t),
                              cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    rearrange_kernel<<<blocks, threads>>>(out, in, static_cast<int>(esize), d_shape,
                                          d_strides, ndim, total);
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));

    CHECK_ILUVATAR(cudaFree(d_strides));
    CHECK_ILUVATAR(cudaFree(d_shape));
}

} // namespace llaisys::ops::iluvatar
