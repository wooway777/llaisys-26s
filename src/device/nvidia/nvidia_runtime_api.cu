#include "../runtime_api.hpp"
#include "cuda_runtime.h"

#include <cstdlib>
#include <cstring>

namespace llaisys::device::nvidia {

namespace runtime_api {

static void checkCudaError(cudaError_t err) {
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] CUDA error: " << cudaGetErrorString(err) << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("CUDA error");
    }
}

static cudaMemcpyKind toCudaMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        return cudaMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D:
        return cudaMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H:
        return cudaMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D:
        return cudaMemcpyDeviceToDevice;
    default:
        CHECK_ARGUMENT(false, "invalid memcpy kind");
        return cudaMemcpyHostToHost;
    }
}

int getDeviceCount() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] Failed to get device count: "
                  << cudaGetErrorString(err) << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("Failed to get device count");
    }
    return count;    
}

void setDevice(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] Failed to set device " << device_id << ": "
                  << cudaGetErrorString(err) << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("Failed to set device");
    }
}

void deviceSynchronize() {
    checkCudaError(cudaDeviceSynchronize());
}

llaisysStream_t createStream() {
    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream));
    return (llaisysStream_t)stream;
}

void destroyStream(llaisysStream_t stream) {
    if (stream != nullptr) {
        checkCudaError(cudaStreamDestroy((cudaStream_t)stream));
    }
}

void streamSynchronize(llaisysStream_t stream) {
    checkCudaError(cudaStreamSynchronize((cudaStream_t)stream));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    checkCudaError(cudaMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    checkCudaError(cudaFree(ptr));
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    checkCudaError(cudaMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    checkCudaError(cudaFreeHost(ptr));
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    checkCudaError(cudaMemcpy(dst, src, size, toCudaMemcpyKind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    checkCudaError(cudaMemcpyAsync(dst, src, size, toCudaMemcpyKind(kind), (cudaStream_t)stream));
}

static const LlaisysRuntimeAPI RUNTIME_API = {
    &getDeviceCount,
    &setDevice,
    &deviceSynchronize,
    &createStream,
    &destroyStream,
    &streamSynchronize,
    &mallocDevice,
    &freeDevice,
    &mallocHost,
    &freeHost,
    &memcpySync,
    &memcpyAsync};

} // namespace runtime_api

const LlaisysRuntimeAPI *getRuntimeAPI() {
    return &runtime_api::RUNTIME_API;
}
} // namespace llaisys::device::nvidia
