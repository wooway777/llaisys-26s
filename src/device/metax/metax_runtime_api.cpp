#include "../runtime_api.hpp"

#include <mc_runtime.h>

#include <sstream>
#include <stdexcept>

namespace llaisys::device::metax {

namespace runtime_api {

namespace {

void checkMaca(mcError_t status, const char *expression, const char *file, int line) {
    if (status == mcSuccess) {
        return;
    }

    std::ostringstream message;
    message << "MACA Runtime error at " << file << ':' << line << " while calling "
            << expression << ": " << mcGetErrorString(status);
    throw std::runtime_error(message.str());
}

#define MACA_CHECK(expression) checkMaca((expression), #expression, __FILE__, __LINE__)

mcMemcpyKind toMacaMemcpyKind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("Unsupported LLAISYS memcpy kind");
    }
}

} // namespace

int getDeviceCount() {
    int count = 0;
    MACA_CHECK(mcGetDeviceCount(&count));
    return count;
}

void setDevice(int device_id) {
    MACA_CHECK(mcSetDevice(device_id));
}

void deviceSynchronize() {
    MACA_CHECK(mcDeviceSynchronize());
}

llaisysStream_t createStream() {
    mcStream_t stream = nullptr;
    MACA_CHECK(mcStreamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream != nullptr) {
        MACA_CHECK(mcStreamDestroy(reinterpret_cast<mcStream_t>(stream)));
    }
}

void streamSynchronize(llaisysStream_t stream) {
    MACA_CHECK(mcStreamSynchronize(reinterpret_cast<mcStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    MACA_CHECK(mcMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr != nullptr) {
        MACA_CHECK(mcFree(ptr));
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    MACA_CHECK(mcMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    if (ptr != nullptr) {
        MACA_CHECK(mcFreeHost(ptr));
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    MACA_CHECK(mcMemcpy(dst, src, size, toMacaMemcpyKind(kind)));
}

void memcpyAsync(
    void *dst,
    const void *src,
    size_t size,
    llaisysMemcpyKind_t kind,
    llaisysStream_t stream) {
    MACA_CHECK(mcMemcpyAsync(
        dst,
        src,
        size,
        toMacaMemcpyKind(kind),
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
