#include "nvidia_resource.cuh"

#include <cuda_runtime.h>

namespace llaisys::device::nvidia {

Resource::Resource(int device_id) : llaisys::device::DeviceResource(LLAISYS_DEVICE_NVIDIA, device_id) {
    cudaSetDevice(device_id);
}

Resource::~Resource() {
    // CUDA resources are managed by CUDA runtime
}

} // namespace llaisys::device::nvidia
