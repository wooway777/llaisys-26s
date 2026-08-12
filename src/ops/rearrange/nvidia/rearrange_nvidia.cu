#include "rearrange_nvidia.cuh"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {
void rearrange(std::byte *out, const std::byte *in, size_t size) {
    cudaMemcpy(out, in, size, cudaMemcpyDeviceToDevice);
}
} // namespace llaisys::ops::nvidia
