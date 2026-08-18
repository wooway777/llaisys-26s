#include "iluvatar_resource.cuh"

#include <cuda_runtime.h>

#include <memory>
#include <unordered_map>

namespace llaisys::device::iluvatar {

Resource::Resource(int device_id) : llaisys::device::DeviceResource(LLAISYS_DEVICE_ILUVATAR, device_id), _cublas_handle(nullptr) {
    cudaError_t cuda_status = cudaSetDevice(device_id);

    ASSERT(
        cuda_status == cudaSuccess,
        cudaGetErrorString(cuda_status));

    const cublasStatus_t create_status =
        cublasCreate(&_cublas_handle);

    ASSERT(
        create_status == CUBLAS_STATUS_SUCCESS,
        "Failed to create cuBLAS handle.");

    const cublasStatus_t math_status =
        cublasSetMathMode(
            _cublas_handle,
            CUBLAS_DEFAULT_MATH);

    ASSERT(
        math_status == CUBLAS_STATUS_SUCCESS,
        "Failed to configure cuBLAS math mode.");
}

Resource::~Resource() {
    if (_cublas_handle != nullptr) {
        cudaSetDevice(this->getDeviceId());
        cublasDestroy(_cublas_handle);
        _cublas_handle = nullptr;
    }
}

cublasHandle_t Resource::cublasHandle() const {
    return _cublas_handle;
}

Resource &getResource() {
    int device_id = 0;

    const cudaError_t status =
        cudaGetDevice(&device_id);

    ASSERT(
        status == cudaSuccess,
        cudaGetErrorString(status));

    static thread_local
        std::unordered_map<int, std::unique_ptr<Resource>>
            resources;

    auto &resource = resources[device_id];

    if (resource == nullptr) {
        resource = std::make_unique<Resource>(device_id);
    }

    return *resource;
}

} // namespace llaisys::device::iluvatar
