// 作业4：NVIDIA CUDA Runtime API 实现。
// CPU 版（cpu_runtime_api.cpp）用 std::malloc/std::memcpy，这里换成对应 CUDA API。
// 框架所有内存/拷贝都走这套接口，实现好后 GPU 张量即可自动工作。
#include "../runtime_api.hpp"

#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

// 检查 CUDA 返回值，出错则打印并抛异常（便于定位）
#define CUDA_ERR(call)                                                                   \
    do {                                                                                 \
        cudaError_t e__ = (call);                                                        \
        if (e__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[CUDA] %s at %s:%d\n", cudaGetErrorString(e__),        \
                         __FILE__, __LINE__);                                            \
            throw std::runtime_error("CUDA error");                                      \
        }                                                                                \
    } while (0)

namespace llaisys::device::nvidia {

namespace runtime_api {

// 返回 GPU 数量
int getDeviceCount() {
    int count = 0;
    CUDA_ERR(cudaGetDeviceCount(&count));
    return count;
}

// 切换当前线程的 CUDA 设备
void setDevice(int device_id) {
    CUDA_ERR(cudaSetDevice(device_id));
}

// 等所有 kernel 跑完（测试里同步用）
void deviceSynchronize() {
    CUDA_ERR(cudaDeviceSynchronize());
}

// 创建流（GPU 上的任务队列），返回不透明句柄
llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;
    CUDA_ERR(cudaStreamCreate(&stream));
    return (llaisysStream_t)stream;
}

void destroyStream(llaisysStream_t stream) {
    CUDA_ERR(cudaStreamDestroy((cudaStream_t)stream));
}

void streamSynchronize(llaisysStream_t stream) {
    CUDA_ERR(cudaStreamSynchronize((cudaStream_t)stream));
}

// 显存分配 / 释放
void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    CUDA_ERR(cudaMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    CUDA_ERR(cudaFree(ptr));
}

// 页锁定主机内存：可被 GPU 直接 DMA，host↔device 拷贝更快
void *mallocHost(size_t size) {
    void *ptr = nullptr;
    CUDA_ERR(cudaMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    CUDA_ERR(cudaFreeHost(ptr));
}

// 同步拷贝。注意 LLAISYS 的 MemcpyKind 枚举与 cudaMemcpyKind 数值完全一致，可直接强转。
void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    CUDA_ERR(cudaMemcpy(dst, src, size, (cudaMemcpyKind)kind));
}

// 异步拷贝：放入流，不阻塞 CPU（测试未用到，实现保持一致即可）
void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    CUDA_ERR(cudaMemcpyAsync(dst, src, size, (cudaMemcpyKind)kind, (cudaStream_t)stream));
}

// 接口表：12 个函数指针，结构与 cpu_runtime_api.cpp 完全一致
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
