#include "../runtime_api.hpp"
#include "nvidia_common.cuh"

namespace llaisys::device::nvidia {

namespace runtime_api {
int getDeviceCount() {
    int count = 0;
    LLAISYS_GPU_CHECK(gpu::getDeviceCount(&count));
    return count;
}

void setDevice(int device) {
    LLAISYS_GPU_CHECK(gpu::setDevice(device));
}

void deviceSynchronize() {
    LLAISYS_GPU_CHECK(gpu::deviceSynchronize());
}

llaisysStream_t createStream() {
    gpu::Stream stream = nullptr;
    LLAISYS_GPU_CHECK(gpu::streamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    LLAISYS_GPU_CHECK(gpu::streamDestroy(gpu::stream(stream)));
}

void streamSynchronize(llaisysStream_t stream) {
    LLAISYS_GPU_CHECK(gpu::streamSynchronize(gpu::stream(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    LLAISYS_GPU_CHECK(gpu::mallocDevice(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    LLAISYS_GPU_CHECK(gpu::freeDevice(ptr));
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    LLAISYS_GPU_CHECK(gpu::mallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    LLAISYS_GPU_CHECK(gpu::freeHost(ptr));
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    LLAISYS_GPU_CHECK(gpu::memcpy(dst, src, size, gpu::memcpyKind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    LLAISYS_GPU_CHECK(gpu::memcpyAsync(dst, src, size, gpu::memcpyKind(kind), gpu::stream(stream)));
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
