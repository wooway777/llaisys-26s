#include "rearrange_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

#define LLAISYS_MAX_NDIM 8

struct RearrangeParams {
    size_t shape[LLAISYS_MAX_NDIM];
    ptrdiff_t in_strides[LLAISYS_MAX_NDIM];
    ptrdiff_t out_strides[LLAISYS_MAX_NDIM];
    int ndim;
    size_t numel;
    size_t esize;
};

// One thread per element: decompose the flat index into coordinates and copy.
__global__ void rearrange_kernel(RearrangeParams p, const uint8_t *in, uint8_t *out) {
    const size_t flat = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (flat >= p.numel) {
        return;
    }
    size_t remaining = flat;
    ptrdiff_t in_off = 0;
    ptrdiff_t out_off = 0;
    for (int d = p.ndim - 1; d >= 0; d--) {
        const size_t coord = remaining % p.shape[d];
        remaining /= p.shape[d];
        in_off += static_cast<ptrdiff_t>(coord) * p.in_strides[d];
        out_off += static_cast<ptrdiff_t>(coord) * p.out_strides[d];
    }
    const uint8_t *src = in + in_off * static_cast<ptrdiff_t>(p.esize);
    uint8_t *dst = out + out_off * static_cast<ptrdiff_t>(p.esize);
    for (size_t b = 0; b < p.esize; b++) {
        dst[b] = src[b];
    }
}

namespace llaisys::ops::nvidia {
void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t dtype,
               const std::vector<size_t> &shape,
               const std::vector<ptrdiff_t> &in_strides,
               const std::vector<ptrdiff_t> &out_strides) {
    CHECK_ARGUMENT(shape.size() <= LLAISYS_MAX_NDIM, "rearrange: ndim exceeds device limit");

    RearrangeParams p{};
    p.ndim = static_cast<int>(shape.size());
    p.numel = 1;
    p.esize = utils::dsize(dtype);
    for (size_t i = 0; i < shape.size(); i++) {
        p.shape[i] = shape[i];
        p.in_strides[i] = in_strides[i];
        p.out_strides[i] = out_strides[i];
        p.numel *= shape[i];
    }
    if (p.numel == 0) {
        return;
    }

    const int block = 256;
    const int grid = static_cast<int>((p.numel + block - 1) / block);
    rearrange_kernel<<<grid, block>>>(p, reinterpret_cast<const uint8_t *>(in),
                                      reinterpret_cast<uint8_t *>(out));
}
} // namespace llaisys::ops::nvidia
