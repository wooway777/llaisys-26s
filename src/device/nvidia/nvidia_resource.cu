#include "nvidia_resource.cuh"

#include <memory>
#include <unordered_map>

namespace llaisys::device::nvidia {

Resource::Resource(int device_id)
    : llaisys::device::DeviceResource(LLAISYS_DEVICE_NVIDIA, device_id),
      _blas_handle(nullptr) {
    LLAISYS_GPU_CHECK(gpu::setDevice(device_id));
    LLAISYS_GPU_BLAS_CHECK(gpu::blasCreate(&_blas_handle));
}

Resource::~Resource() {
    if (_blas_handle != nullptr) {
        gpu::blasDestroy(_blas_handle);
        _blas_handle = nullptr;
    }
}

gpu::BlasHandle Resource::blasHandle(llaisysStream_t stream) {
    LLAISYS_GPU_BLAS_CHECK(gpu::blasSetStream(_blas_handle, gpu::stream(stream)));
    return _blas_handle;
}

Resource &resource(int device_id) {
    thread_local std::unordered_map<int, std::unique_ptr<Resource>> resources;
    auto &entry = resources[device_id];
    if (!entry) {
        entry = std::make_unique<Resource>(device_id);
    }
    return *entry;
}

} // namespace llaisys::device::nvidia
