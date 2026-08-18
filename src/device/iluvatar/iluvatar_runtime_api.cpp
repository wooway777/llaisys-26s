#include "../runtime_api.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace llaisys::device::iluvatar {

namespace runtime_api {
int getDeviceCount() {
    int count = 0;

    const cudaError_t status = cudaGetDeviceCount(&count);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));

    return count;
}

void setDevice(int device_id) {
    const cudaError_t status = cudaSetDevice(device_id);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

void deviceSynchronize() {
    const cudaError_t status = cudaDeviceSynchronize();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;

    const cudaError_t status = cudaStreamCreate(&stream);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));

    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    const cudaError_t status = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}
void streamSynchronize(llaisysStream_t stream) {
    const cudaError_t status = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;

    const cudaError_t status = cudaMalloc(&ptr, size);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));

    return ptr;
}

void freeDevice(void *ptr) {
    const cudaError_t status = cudaFree(ptr);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;

    const cudaError_t status = cudaMallocHost(&ptr, size);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));

    return ptr;
}

void freeHost(void *ptr) {
    const cudaError_t status = cudaFreeHost(ptr);
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    CHECK_ARGUMENT(kind >= LLAISYS_MEMCPY_H2H && kind <= LLAISYS_MEMCPY_D2D, "invalid CUDA memcpy kind");

    const cudaError_t status = cudaMemcpy(dst, src, size, static_cast<cudaMemcpyKind>(kind));

    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    CHECK_ARGUMENT(kind >= LLAISYS_MEMCPY_H2H && kind <= LLAISYS_MEMCPY_D2D, "invalid CUDA memcpy kind");

    const cudaError_t status = cudaMemcpyAsync(dst, src, size, static_cast<cudaMemcpyKind>(kind),
        reinterpret_cast<cudaStream_t>(stream));

    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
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
} // namespace llaisys::device::iluvatar
