#include "../runtime_api.hpp"

#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace llaisys::device::nvidia {

namespace runtime_api {
int getDeviceCount() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to get device count: " + std::string(cudaGetErrorString(err)));
    }

    return count;
}

void setDevice(int device) {
    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to set device: " + std::string(cudaGetErrorString(err)));
    }
}

void deviceSynchronize() {
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to synchronize device: " + std::string(cudaGetErrorString(err)));
    }
}

llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;
    cudaError_t err = cudaStreamCreate(&stream);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to create stream: " + std::string(cudaGetErrorString(err)));
    }

    return static_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    cudaError_t err = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to destroy stream: " + std::string(cudaGetErrorString(err)));
    }
}
void streamSynchronize(llaisysStream_t stream) {
    cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to synchronize stream: " + std::string(cudaGetErrorString(err)));
    }
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate device memory: " + std::string(cudaGetErrorString(err)));
    }
    return ptr;
}

void freeDevice(void *ptr) {
    cudaError_t err = cudaFree(ptr);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to free device memory: " + std::string(cudaGetErrorString(err)));
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    cudaError_t err = cudaMallocHost(&ptr, size);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate host memory: " + std::string(cudaGetErrorString(err)));
    }
    return ptr;
}

void freeHost(void *ptr) {
    cudaError_t err = cudaFreeHost(ptr);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to free host memory: " + std::string(cudaGetErrorString(err)));
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    cudaError_t err = cudaMemcpy(dst, src, size, static_cast<cudaMemcpyKind>(kind));
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to copy memory synchronously: " + std::string(cudaGetErrorString(err)));
    }
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    cudaError_t err = cudaMemcpyAsync(dst, src, size, static_cast<cudaMemcpyKind>(kind), static_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to copy memory asynchronously: " + std::string(cudaGetErrorString(err)));
    }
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
