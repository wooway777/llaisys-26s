#include "rearrange_musa.hpp"
#include <musa_runtime.h>
#include "../../../utils.hpp"

namespace llaisys::ops::musa {

void rearrange(std::byte *out, const std::byte *in, size_t numel, size_t elem_size) {
    if (numel == 0 || out == nullptr || in == nullptr) return;
    size_t bytes = numel * elem_size;
    musaMemcpy(out, in, bytes, musaMemcpyDeviceToDevice);
}

} // namespace llaisys::ops::musa
