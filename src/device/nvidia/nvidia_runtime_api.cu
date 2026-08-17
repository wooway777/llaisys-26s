#include "../runtime_api.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace llaisys::device::nvidia {

namespace runtime_api {

namespace {
void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] CUDA " << what << ": " << cudaGetErrorString(err) << std::endl;
        throw std::runtime_error(std::string("CUDA ") + what);
    }
}
} // namespace

int getDeviceCount() {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    return count;
}

void setDevice(int device_id) {
    check(cudaSetDevice(device_id), "cudaSetDevice");
}

void deviceSynchronize() {
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

llaisysStream_t createStream() {
    // Legacy default stream, mirroring the CPU null-stream behaviour.
    return (llaisysStream_t)0;
}

void destroyStream(llaisysStream_t) {
    // The legacy default stream cannot be destroyed.
}

void streamSynchronize(llaisysStream_t stream) {
    check(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)), "cudaStreamSynchronize");
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    check(cudaMalloc(&ptr, size), "cudaMalloc");
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr) {
        check(cudaFree(ptr), "cudaFree");
    }
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    check(cudaMallocHost(&ptr, size), "cudaMallocHost");
    return ptr;
}

void freeHost(void *ptr) {
    if (ptr) {
        check(cudaFreeHost(ptr), "cudaFreeHost");
    }
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    // llaisysMemcpyKind_t values match cudaMemcpyKind (H2H=0, H2D=1, D2H=2, D2D=3).
    check(cudaMemcpy(dst, src, size, static_cast<cudaMemcpyKind>(kind)), "cudaMemcpy");
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    check(cudaMemcpyAsync(dst, src, size, static_cast<cudaMemcpyKind>(kind),
                          reinterpret_cast<cudaStream_t>(stream)),
          "cudaMemcpyAsync");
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
