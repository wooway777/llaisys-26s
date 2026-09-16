#include "rearrange_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t dtype,
               const std::vector<size_t> &shape,
               const std::vector<ptrdiff_t> &in_strides,
               const std::vector<ptrdiff_t> &out_strides) {
    // Generic strided copy: pure data movement, so no dtype dispatch.
    const size_t esize = utils::dsize(dtype);
    const size_t ndim = shape.size();
    size_t numel = 1;
    for (auto s : shape) {
        numel *= s;
    }

    std::vector<size_t> idx(ndim, 0);
    for (size_t flat = 0; flat < numel; flat++) {
        ptrdiff_t in_off = 0;
        ptrdiff_t out_off = 0;
        for (size_t d = 0; d < ndim; d++) {
            in_off += static_cast<ptrdiff_t>(idx[d]) * in_strides[d];
            out_off += static_cast<ptrdiff_t>(idx[d]) * out_strides[d];
        }
        std::memcpy(out + out_off * static_cast<ptrdiff_t>(esize),
                    in + in_off * static_cast<ptrdiff_t>(esize), esize);
        for (size_t d = ndim; d-- > 0;) {
            if (++idx[d] < shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}
} // namespace llaisys::ops::cpu
