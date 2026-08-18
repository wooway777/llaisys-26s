// 作业4（国产卡部分）：CoreX（天垓）CUDA Runtime API 实现。
// CPU 版用 std::malloc/std::memcpy，这里换成天垓 SDK 的对应 CUDA 兼容 API。
// 框架所有内存/拷贝都走这套接口，实现好后 GPU 张量即可自动工作。
#include "../runtime_api.hpp"

#include "corex_check.cuh"

#include <cuda_runtime.h>

namespace llaisys::device::corex {
namespace runtime_api {

// LLAISYS 的 MemcpyKind 枚举映射到天垓的 cudaMemcpyKind（显式映射，避免依赖两者数值一致）
cudaMemcpyKind toCorexMemcpyKind(llaisysMemcpyKind_t kind) {
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        return cudaMemcpyHostToHost;
    case LLAISYS_MEMCPY_H2D:
        return cudaMemcpyHostToDevice;
    case LLAISYS_MEMCPY_D2H:
        return cudaMemcpyDeviceToHost;
    case LLAISYS_MEMCPY_D2D:
        return cudaMemcpyDeviceToDevice;
    default:
        throw std::runtime_error("Unsupported CoreX memcpy kind.");
    }
}

// 返回 GPU 数量；无卡时返回 0（cudaErrorNoDevice 不算错误）
int getDeviceCount() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice) {
        cudaGetLastError();
        return 0;
    }
    COREX_CHECK(status);
    return count;
}

// 切换当前线程的 CoreX 设备
void setDevice(int device) {
    COREX_CHECK(cudaSetDevice(device));
}

// 等所有 kernel 跑完（测试里同步用）
void deviceSynchronize() {
    COREX_CHECK(cudaDeviceSynchronize());
}

// 创建流（设备上的任务队列），返回不透明句柄
llaisysStream_t createStream() {
    cudaStream_t stream = nullptr;
    COREX_CHECK(cudaStreamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream != nullptr) {
        COREX_CHECK(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
    }
}

void streamSynchronize(llaisysStream_t stream) {
    COREX_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

// 显存分配 / 释放
void *mallocDevice(size_t size) {
    if (size == 0) {
        return nullptr;
    }
    void *pointer = nullptr;
    COREX_CHECK(cudaMalloc(&pointer, size));
    return pointer;
}

void freeDevice(void *pointer) {
    if (pointer != nullptr) {
        COREX_CHECK(cudaFree(pointer));
    }
}

// 页锁定主机内存：可被设备直接 DMA，host↔device 拷贝更快
void *mallocHost(size_t size) {
    if (size == 0) {
        return nullptr;
    }
    void *pointer = nullptr;
    COREX_CHECK(cudaMallocHost(&pointer, size));
    return pointer;
}

void freeHost(void *pointer) {
    if (pointer != nullptr) {
        COREX_CHECK(cudaFreeHost(pointer));
    }
}

void memcpySync(void *dst, const void *src, size_t size,
                llaisysMemcpyKind_t kind) {
    if (size != 0) {
        COREX_CHECK(cudaMemcpy(dst, src, size, toCorexMemcpyKind(kind)));
    }
}

void memcpyAsync(void *dst, const void *src, size_t size,
                 llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    if (size != 0) {
        COREX_CHECK(cudaMemcpyAsync(
            dst, src, size, toCorexMemcpyKind(kind),
            reinterpret_cast<cudaStream_t>(stream)));
    }
}

// 接口表：12 个函数指针，结构与 cpu/nvidia 完全一致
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

} // namespace llaisys::device::corex
