#include "../runtime_api.hpp"

#include <mcr/mc_runtime_api.h>

#include <stdexcept>
#include <string>

namespace llaisys::device::metax {
namespace runtime_api {
namespace {

void checkMc(mcError_t status, const char *operation) {
    if (status != mcSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + mcGetErrorString(status));
    }
}

mcMemcpyKind memcpyKind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("Invalid LLAISYS memcpy direction");
    }
}

} // namespace

int getDeviceCount() {
    int count = 0;
    checkMc(mcGetDeviceCount(&count), "mcGetDeviceCount");
    return count;
}

void setDevice(int device) {
    checkMc(mcSetDevice(device), "mcSetDevice");
}

void deviceSynchronize() {
    checkMc(mcDeviceSynchronize(), "mcDeviceSynchronize");
}

llaisysStream_t createStream() {
    mcStream_t stream = nullptr;
    checkMc(mcStreamCreate(&stream), "mcStreamCreate");
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream != nullptr) {
        checkMc(
            mcStreamDestroy(reinterpret_cast<mcStream_t>(stream)),
            "mcStreamDestroy");
    }
}

void streamSynchronize(llaisysStream_t stream) {
    checkMc(
        mcStreamSynchronize(reinterpret_cast<mcStream_t>(stream)),
        "mcStreamSynchronize");
}

void *mallocDevice(size_t size) {
    void *pointer = nullptr;
    checkMc(mcMalloc(&pointer, size), "mcMalloc");
    return pointer;
}

void freeDevice(void *pointer) {
    if (pointer != nullptr) {
        checkMc(mcFree(pointer), "mcFree");
    }
}

void *mallocHost(size_t size) {
    void *pointer = nullptr;
    checkMc(
        mcMallocHost(&pointer, size, mcMallocHostDefault),
        "mcMallocHost");
    return pointer;
}

void freeHost(void *pointer) {
    if (pointer != nullptr) {
        checkMc(mcFreeHost(pointer), "mcFreeHost");
    }
}

void memcpySync(
    void *destination,
    const void *source,
    size_t size,
    llaisysMemcpyKind_t kind) {

    checkMc(
        mcMemcpy(destination, source, size, memcpyKind(kind)),
        "mcMemcpy");
}

void memcpyAsync(
    void *destination,
    const void *source,
    size_t size,
    llaisysMemcpyKind_t kind,
    llaisysStream_t stream) {

    checkMc(
        mcMemcpyAsync(
            destination,
            source,
            size,
            memcpyKind(kind),
            reinterpret_cast<mcStream_t>(stream)),
        "mcMemcpyAsync");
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
