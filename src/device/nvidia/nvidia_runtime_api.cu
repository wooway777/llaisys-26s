#include "../runtime_api.hpp"
#include "../src/utils/check.hpp"
#include "llaisys.h"

#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

cudaMemcpyKind toCudaMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H: return cudaMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D: return cudaMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H: return cudaMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D: return cudaMemcpyDeviceToDevice;
    }
    EXCEPTION_UNSUPPORTED_DEVICE;
}

namespace llaisys::device::nvidia {

namespace runtime_api {
int getDeviceCount() {
    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess) {
        return 0; // 无 CUDA 设备/驱动不可用：视为 0 个设备，由上层跳过
    }
    return n;
}

void setDevice(int id) {
    ASSERT(cudaSetDevice(id) == cudaSuccess, "cudaSetDevice failed");
}

void deviceSynchronize() {
    ASSERT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
}

llaisysStream_t createStream() {
    cudaStream_t stream;
    cudaError_t err = cudaStreamCreate(&stream);
    ASSERT(err == cudaSuccess, "createStream failed");
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    ASSERT(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess, "destroyStream failed");
}
void streamSynchronize(llaisysStream_t stream) {
    ASSERT(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess, "streamSynchronize failed");
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    ASSERT(cudaMalloc(&ptr, size) == cudaSuccess, "cudaMalloc failed");
    return ptr;
}

void freeDevice(void *ptr) {
    ASSERT(cudaFree(ptr) == cudaSuccess, "cudaFree failed");
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    ASSERT(cudaMallocHost(&ptr, size) == cudaSuccess, "cudaMallocHost failed");
    return ptr;
}

void freeHost(void *ptr) {
    ASSERT(cudaFreeHost(ptr) == cudaSuccess, "cudaFreeHost failed");
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    ASSERT(cudaMemcpy(dst, src, size, toCudaMemcpyKind(kind)) == cudaSuccess, "cudaMemcpy failed");
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    ASSERT(cudaMemcpyAsync(dst, src, size, toCudaMemcpyKind(kind), static_cast<cudaStream_t>(stream)) == cudaSuccess, "cudaMemcpyAsync failed");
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
