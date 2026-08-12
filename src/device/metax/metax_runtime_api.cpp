#include "../runtime_api.hpp"

#include <mcr/mc_runtime_api.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <iostream>

namespace llaisys::device::metax {

namespace runtime_api {

static void checkMc(mcError_t err, const char *expr) {
    if (err != mcSuccess) {
        const char *msg = mcGetErrorString(err);
        throw std::runtime_error(
            std::string("MXMACA runtime error from ") +
            expr +
            ": " +
            (msg == nullptr ? "unknown" : msg));
    }
}

#define LLAISYS_MC_CHECK(expr) checkMc((expr), #expr)

mcMemcpyKind toMcMemcpyKind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("invalid memcpy kind");
    }
}

int getDeviceCount() {
    int count = 0;
    mcError_t err = mcGetDeviceCount(&count);

    if (err != mcSuccess) {
        const char *msg = mcGetErrorString(err);
        std::cerr << "[METAX] mcGetDeviceCount failed: "
                  << (msg == nullptr ? "unknown" : msg)
                  << std::endl;
        return 0;
    }

    std::cerr << "[METAX] device count = " << count << std::endl;
    return count;
}

void setDevice(int device_id) {
    LLAISYS_MC_CHECK(mcSetDevice(device_id));
}

void deviceSynchronize() {
    LLAISYS_MC_CHECK(mcDeviceSynchronize());
}

llaisysStream_t createStream() {
    mcStream_t stream = nullptr;
    LLAISYS_MC_CHECK(mcStreamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream == nullptr) {
        return;
    }

    LLAISYS_MC_CHECK(mcStreamDestroy(reinterpret_cast<mcStream_t>(stream)));
}

void streamSynchronize(llaisysStream_t stream) {
    LLAISYS_MC_CHECK(mcStreamSynchronize(reinterpret_cast<mcStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    if (size == 0) {
        return nullptr;
    }

    void *ptr = nullptr;
    LLAISYS_MC_CHECK(mcMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr == nullptr) {
        return;
    }

    LLAISYS_MC_CHECK(mcFree(ptr));
}

void *mallocHost(size_t size) {
    if (size == 0) {
        return nullptr;
    }

    void *ptr = nullptr;


#ifdef mcHostAlloc
    LLAISYS_MC_CHECK(mcHostAlloc(&ptr, size, 0));
#else
    ptr = std::malloc(size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
#endif

    return ptr;
}

void freeHost(void *ptr) {
    if (ptr == nullptr) {
        return;
    }

#ifdef mcFreeHost
    LLAISYS_MC_CHECK(mcFreeHost(ptr));
#else
    std::free(ptr);
#endif
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    if (size == 0) {
        return;
    }

    LLAISYS_MC_CHECK(mcMemcpy(dst, src, size, toMcMemcpyKind(kind)));
}

void memcpyAsync(
    void *dst,
    const void *src,
    size_t size,
    llaisysMemcpyKind_t kind,
    llaisysStream_t stream) {
    if (size == 0) {
        return;
    }

    LLAISYS_MC_CHECK(mcMemcpyAsync(
        dst,
        src,
        size,
        toMcMemcpyKind(kind),
        reinterpret_cast<mcStream_t>(stream)));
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