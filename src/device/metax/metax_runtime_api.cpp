#include "../runtime_api.hpp"

#include <cstdlib>
#include <cstring>
#include <mcr/mc_runtime_api.h>

namespace llaisys::device::metax {

namespace runtime_api {
int getDeviceCount() {
    int count = 0;
    mcError_t err = mcGetDeviceCount(&count);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to get device count: " + std::string(mcGetErrorString(err)));
    }

    return count;
}

void setDevice(int device) {
    mcError_t err = mcSetDevice(device);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to set device: " + std::string(mcGetErrorString(err)));
    }
}

void deviceSynchronize() {
    mcError_t err = mcDeviceSynchronize();
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to synchronize device: " + std::string(mcGetErrorString(err)));
    }
}

llaisysStream_t createStream() {
    mcStream_t stream = nullptr;
    mcError_t err = mcStreamCreate(&stream);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to create stream: " + std::string(mcGetErrorString(err)));
    }

    return static_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    mcError_t err = mcStreamDestroy(static_cast<mcStream_t>(stream));
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to destroy stream: " + std::string(mcGetErrorString(err)));
    }
}
void streamSynchronize(llaisysStream_t stream) {
    mcError_t err = mcStreamSynchronize(static_cast<mcStream_t>(stream));
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to synchronize stream: " + std::string(mcGetErrorString(err)));
    }
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    mcError_t err = mcMalloc(&ptr, size);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to allocate device memory: " + std::string(mcGetErrorString(err)));
    }
    return ptr;
}

void freeDevice(void *ptr) {
    mcError_t err = mcFree(ptr);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to free device memory: " + std::string(mcGetErrorString(err)));
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    mcError_t err = mcMallocHost(&ptr, size);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to allocate host memory: " + std::string(mcGetErrorString(err)));
    }
    return ptr;
}

void freeHost(void *ptr) {
    mcError_t err = mcFreeHost(ptr);
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to free host memory: " + std::string(mcGetErrorString(err)));
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    mcError_t err = mcMemcpy(dst, src, size, static_cast<mcMemcpyKind>(kind));
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to copy memory synchronously: " + std::string(mcGetErrorString(err)));
    }
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    mcError_t err = mcMemcpyAsync(dst, src, size, static_cast<mcMemcpyKind>(kind), static_cast<mcStream_t>(stream));
    if (err != mcSuccess) {
        throw std::runtime_error("Failed to copy memory asynchronously: " + std::string(mcGetErrorString(err)));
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
} // namespace llaisys::device::metax
