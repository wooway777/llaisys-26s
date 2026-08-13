#include "rearrange_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>
#include <vector>

namespace llaisys::ops::cpu {

void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t type,
               const size_t *shape, const ptrdiff_t *strides, size_t ndim) {
    size_t esize = llaisys::utils::dsize(type);

    // Total number of elements.
    size_t total = 1;
    for (size_t d = 0; d < ndim; d++) {
        total *= shape[d];
    }

    // Iterate over all logical coordinates using an odometer counter.
    std::vector<size_t> coord(ndim, 0);
    size_t out_idx = 0;
    for (size_t e = 0; e < total; e++) {
        // Compute byte offset into the (strided) source.
        // Note: strides are in elements, so scale by element size for bytes.
        ptrdiff_t in_offset = 0;
        for (size_t d = 0; d < ndim; d++) {
            in_offset += static_cast<ptrdiff_t>(coord[d]) * strides[d] * static_cast<ptrdiff_t>(esize);
        }
        std::memcpy(out + out_idx * esize, in + in_offset, esize);
        out_idx++;

        // Increment coordinate (last dim fastest), matching contiguous layout.
        for (size_t d = ndim; d-- > 0;) {
            coord[d]++;
            if (coord[d] < shape[d]) {
                break;
            }
            coord[d] = 0;
        }
    }
}

} // namespace llaisys::ops::cpu
