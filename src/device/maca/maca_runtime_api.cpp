#include "../runtime_api.hpp"

#include <mc_runtime.h>

#include <iostream>
#include <stdexcept>

namespace llaisys::device::maca {

namespace runtime_api {
static void checkMaca(mcError_t error, const char *expr) {
    if (error != mcSuccess) {
        std::cerr << "[ERROR] MACA call failed: " << expr << ", error="
                  << mcGetErrorString(error) << std::endl;
        throw std::runtime_error("MACA runtime error");
    }
}

#define CHECK_MACA(EXPR) checkMaca((EXPR), #EXPR)

static mcMemcpyKind toMacaMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        return mcMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D:
        return mcMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H:
        return mcMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D:
        return mcMemcpyDeviceToDevice;
    default:
        throw std::runtime_error("Unsupported memcpy kind");
    }
}

int getDeviceCount() {
    int count = 0;
    CHECK_MACA(mcGetDeviceCount(&count));
    return count;
}

void setDevice(int device_id) {
    CHECK_MACA(mcSetDevice(device_id));
}

void deviceSynchronize() {
    CHECK_MACA(mcDeviceSynchronize());
}

llaisysStream_t createStream() {
    mcStream_t stream = nullptr;
    CHECK_MACA(mcStreamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream != nullptr) {
        CHECK_MACA(mcStreamDestroy(reinterpret_cast<mcStream_t>(stream)));
    }
}

void streamSynchronize(llaisysStream_t stream) {
    CHECK_MACA(mcStreamSynchronize(reinterpret_cast<mcStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    CHECK_MACA(mcMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr != nullptr) {
        CHECK_MACA(mcFree(ptr));
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    CHECK_MACA(mcMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    if (ptr != nullptr) {
        CHECK_MACA(mcFreeHost(ptr));
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    CHECK_MACA(mcMemcpy(dst, src, size, toMacaMemcpyKind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    CHECK_MACA(mcMemcpyAsync(dst, src, size, toMacaMemcpyKind(kind), reinterpret_cast<mcStream_t>(stream)));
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
} // namespace llaisys::device::maca
