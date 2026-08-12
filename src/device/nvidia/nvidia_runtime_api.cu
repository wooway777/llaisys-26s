#include "../runtime_api.hpp"

#ifdef ENABLE_NVIDIA_API

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace llaisys::device::nvidia {

namespace runtime_api {

// CUDA 运行时 API 错误检查宏
#define NVIDIA_CHECK(err)                                                         \
    do {                                                                          \
        cudaError_t __err__ = (err);                                              \
        if (__err__ != cudaSuccess) {                                             \
            std::cerr << "[NVIDIA ERROR] " << cudaGetErrorString(__err__)         \
                      << " in " << __func__ << " @ " << __FILE__ << ":" << __LINE__ \
                      << std::endl;                                               \
            throw std::runtime_error(std::string("NVIDIA runtime error: ") +      \
                                     cudaGetErrorString(__err__));                \
        }                                                                         \
    } while (0)

// 1. 获取可用 GPU 数量
int getDeviceCount() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        return 0; // 若无 GPU 或驱动错误，返回 0 避免阻塞 Context 遍历
    }
    return count;
}

// 2. 设置当前线程绑定的 GPU 设备
void setDevice(int device_id) {
    NVIDIA_CHECK(cudaSetDevice(device_id));
}

// 3. 设备全同步
void deviceSynchronize() {
    NVIDIA_CHECK(cudaDeviceSynchronize());
}

// 4. 创建 CUDA 流
llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;
    NVIDIA_CHECK(cudaStreamCreate(&stream));
    return (llaisysStream_t)stream;
}

// 5. 销毁 CUDA 流
void destroyStream(llaisysStream_t stream) {
    NVIDIA_CHECK(cudaStreamDestroy((cudaStream_t)stream));
}

// 6. 流同步
void streamSynchronize(llaisysStream_t stream) {
    NVIDIA_CHECK(cudaStreamSynchronize((cudaStream_t)stream));
}

// 7. 分配 GPU 设备端显存
void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    NVIDIA_CHECK(cudaMalloc(&ptr, size));
    return ptr;
}

// 8. 释放 GPU 设备端显存
void freeDevice(void *ptr) {
    NVIDIA_CHECK(cudaFree(ptr));
}

// 9. 分配页锁定 (Pinned) 主机端内存
void *mallocHost(size_t size) {
    void *ptr = nullptr;
    NVIDIA_CHECK(cudaMallocHost(&ptr, size));
    return ptr;
}

// 10. 释放页锁定主机端内存
void freeHost(void *ptr) {
    NVIDIA_CHECK(cudaFreeHost(ptr));
}

// 转换 Llaisys 内存拷贝方向为 CUDA 对应方向
static cudaMemcpyKind toCudaMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H: return cudaMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D: return cudaMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H: return cudaMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D: return cudaMemcpyDeviceToDevice;
    default:
        throw std::invalid_argument("invalid llaisys memcpy kind");
    }
}

// 11. 同步内存拷贝
void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    NVIDIA_CHECK(cudaMemcpy(dst, src, size, toCudaMemcpyKind(kind)));
}

// 12. 异步内存拷贝
void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    NVIDIA_CHECK(cudaMemcpyAsync(dst, src, size, toCudaMemcpyKind(kind), (cudaStream_t)stream));
}

// 填充虚表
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

#endif