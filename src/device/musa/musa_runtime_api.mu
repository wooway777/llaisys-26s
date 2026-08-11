#include "../runtime_api.hpp"

#include <musa_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace llaisys::device::musa {

namespace {

inline void checkMusa(musaError_t err, const char *expr, const char *file, int line) {
    if (err != musaSuccess) {
        throw std::runtime_error(
            std::string("[MUSA ERROR] ") + expr + " failed: " + musaGetErrorString(err)
            + " at " + file + ":" + std::to_string(line));
    }
}

#define CHECK_MUSA(call) checkMusa((call), #call, __FILE__, __LINE__)

inline musaMemcpyKind toMusaMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        return musaMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D:
        return musaMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H:
        return musaMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D:
        return musaMemcpyDeviceToDevice;
    default:
        throw std::invalid_argument("unsupported llaisysMemcpyKind_t");
    }
}

} // namespace

namespace runtime_api {

int getDeviceCount() {
    int count = 0;
    CHECK_MUSA(musaGetDeviceCount(&count));
    return count;
}

void setDevice(int device_id) {
    CHECK_MUSA(musaSetDevice(device_id));
}

void deviceSynchronize() {
    CHECK_MUSA(musaDeviceSynchronize());
}

llaisysStream_t createStream() {
    musaStream_t stream = nullptr;
    CHECK_MUSA(musaStreamCreate(&stream));
    return static_cast<llaisysStream_t>(stream);
}

// Runtime teardown runs from the thread-local Context destructor at process exit,
// after the MUSA driver has already torn down its context; calling musaStreamDestroy
// there crashes the driver (NULL jump). The stream is process-lifetime and is
// reclaimed by the driver at exit, so destroy is intentionally a no-op.
void destroyStream(llaisysStream_t) {
}

void streamSynchronize(llaisysStream_t stream) {
    CHECK_MUSA(musaStreamSynchronize(static_cast<musaStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    CHECK_MUSA(musaMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    musaError_t err = musaFree(ptr);
    if (err != musaSuccess) {
        std::cerr << "[MUSA ERROR] musaFree failed: " << musaGetErrorString(err) << std::endl;
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    CHECK_MUSA(musaMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    musaError_t err = musaFreeHost(ptr);
    if (err != musaSuccess) {
        std::cerr << "[MUSA ERROR] musaFreeHost failed: " << musaGetErrorString(err) << std::endl;
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    CHECK_MUSA(musaMemcpy(dst, src, size, toMusaMemcpyKind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    CHECK_MUSA(musaMemcpyAsync(
        dst,
        src,
        size,
        toMusaMemcpyKind(kind),
        static_cast<musaStream_t>(stream)));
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

} // namespace llaisys::device::musa
