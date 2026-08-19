#include "rearrange_nvidia.hpp"
#include <cuda_runtime.h>
#include "../../../utils.hpp"

namespace llaisys::ops::nvidia {

void rearrange(std::byte *out, const std::byte *in, size_t numel, size_t elem_size) {
    if (numel == 0 || out == nullptr || in == nullptr) return;
    size_t bytes = numel * elem_size;
    cudaMemcpy(out, in, bytes, cudaMemcpyDeviceToDevice);
}

} // namespace llaisys::ops::nvidia