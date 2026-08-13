#include "../runtime_api.hpp"

#include "iluvatar_check.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace llaisys::device::iluvatar {

namespace runtime_api {

int getDeviceCount() {
    int count = 0;
    CHECK_ILUVATAR(cudaGetDeviceCount(&count));
    return count;
}

void setDevice(int device_id) {
    CHECK_ILUVATAR(cudaSetDevice(device_id));
}

void deviceSynchronize() {
    CHECK_ILUVATAR(cudaDeviceSynchronize());
}

llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;
    CHECK_ILUVATAR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream == nullptr) {
        return;
    }
    CHECK_ILUVATAR(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
}

void streamSynchronize(llaisysStream_t stream) {
    CHECK_ILUVATAR(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    CHECK_ILUVATAR(cudaMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    CHECK_ILUVATAR(cudaFree(ptr));
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    CHECK_ILUVATAR(cudaMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    CHECK_ILUVATAR(cudaFreeHost(ptr));
}

static cudaMemcpyKind to_cuda_kind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("Invalid memcpy kind.");
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    if (size == 0) {
        return;
    }
    CHECK_ILUVATAR(cudaMemcpy(dst, src, size, to_cuda_kind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind,
                 llaisysStream_t stream) {
    if (size == 0) {
        return;
    }
    CHECK_ILUVATAR(cudaMemcpyAsync(dst, src, size, to_cuda_kind(kind),
                                   reinterpret_cast<cudaStream_t>(stream)));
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
