#pragma once

#include "llaisys.h"

#include <cstddef>
#include <sstream>
#include <stdexcept>

#if defined(LLAISYS_PLATFORM_METAX)
#include <mcblas/mcblas.h>
#include <mcr/mc_runtime.h>
#elif defined(LLAISYS_PLATFORM_NVIDIA)
#include <cublas_v2.h>
#include <cuda_runtime.h>
#else
#error "A CUDA-compatible platform must be selected"
#endif

namespace llaisys::device::nvidia::gpu {

#if defined(LLAISYS_PLATFORM_METAX)
using Error = mcError_t;
using Stream = mcStream_t;
using MemcpyKind = mcMemcpyKind;
using BlasHandle = mcblasHandle_t;
using BlasStatus = mcblasStatus_t;
using BlasDataType = macaDataType;

constexpr Error SUCCESS = mcSuccess;
constexpr BlasStatus BLAS_SUCCESS = MCBLAS_STATUS_SUCCESS;

inline const char *errorString(Error error) { return mcGetErrorString(error); }
inline Error getDeviceCount(int *count) { return mcGetDeviceCount(count); }
inline Error setDevice(int device) { return mcSetDevice(device); }
inline Error deviceSynchronize() { return mcDeviceSynchronize(); }
inline Error streamCreate(Stream *stream) { return mcStreamCreate(stream); }
inline Error streamDestroy(Stream stream) { return mcStreamDestroy(stream); }
inline Error streamSynchronize(Stream stream) { return mcStreamSynchronize(stream); }
inline Error mallocDevice(void **ptr, size_t size) { return mcMalloc(ptr, size); }
inline Error freeDevice(void *ptr) { return mcFree(ptr); }
inline Error mallocHost(void **ptr, size_t size) { return mcMallocHost(ptr, size); }
inline Error freeHost(void *ptr) { return mcFreeHost(ptr); }
inline Error memcpy(void *dst, const void *src, size_t size, MemcpyKind kind) {
    return mcMemcpy(dst, src, size, kind);
}
inline Error memcpyAsync(void *dst, const void *src, size_t size, MemcpyKind kind, Stream stream) {
    return mcMemcpyAsync(dst, src, size, kind, stream);
}
inline Error getLastError() { return mcGetLastError(); }

inline MemcpyKind memcpyKind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("Invalid memcpy kind");
    }
}

inline BlasStatus blasCreate(BlasHandle *handle) { return mcblasCreate(handle); }
inline BlasStatus blasDestroy(BlasHandle handle) { return mcblasDestroy(handle); }
inline BlasStatus blasSetStream(BlasHandle handle, Stream stream) { return mcblasSetStream(handle, stream); }
inline const char *blasStatusString(BlasStatus status) { return mcblasGetStatusString(status); }
inline BlasDataType blasDataType(llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return MACA_R_32F;
    case LLAISYS_DTYPE_F16:
        return MACA_R_16F;
    case LLAISYS_DTYPE_BF16:
        return MACA_R_16BF;
    default:
        throw std::invalid_argument("Unsupported BLAS data type");
    }
}
inline BlasStatus blasGemm(BlasHandle handle, int m, int n, int k,
                           const void *a, int lda, const void *b, int ldb,
                           void *c, int ldc, BlasDataType dtype) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return mcblasGemmEx(handle, MCBLAS_OP_T, MCBLAS_OP_N, m, n, k,
                        &alpha, a, dtype, lda, b, dtype, ldb,
                        &beta, c, dtype, ldc, MCBLAS_COMPUTE_32F,
                        MCBLAS_GEMM_DEFAULT_TENSOR_OP);
}
#else
using Error = cudaError_t;
using Stream = cudaStream_t;
using MemcpyKind = cudaMemcpyKind;
using BlasHandle = cublasHandle_t;
using BlasStatus = cublasStatus_t;
using BlasDataType = cudaDataType_t;

constexpr Error SUCCESS = cudaSuccess;
constexpr BlasStatus BLAS_SUCCESS = CUBLAS_STATUS_SUCCESS;

inline const char *errorString(Error error) { return cudaGetErrorString(error); }
inline Error getDeviceCount(int *count) { return cudaGetDeviceCount(count); }
inline Error setDevice(int device) { return cudaSetDevice(device); }
inline Error deviceSynchronize() { return cudaDeviceSynchronize(); }
inline Error streamCreate(Stream *stream) { return cudaStreamCreate(stream); }
inline Error streamDestroy(Stream stream) { return cudaStreamDestroy(stream); }
inline Error streamSynchronize(Stream stream) { return cudaStreamSynchronize(stream); }
inline Error mallocDevice(void **ptr, size_t size) { return cudaMalloc(ptr, size); }
inline Error freeDevice(void *ptr) { return cudaFree(ptr); }
inline Error mallocHost(void **ptr, size_t size) { return cudaMallocHost(ptr, size); }
inline Error freeHost(void *ptr) { return cudaFreeHost(ptr); }
inline Error memcpy(void *dst, const void *src, size_t size, MemcpyKind kind) {
    return cudaMemcpy(dst, src, size, kind);
}
inline Error memcpyAsync(void *dst, const void *src, size_t size, MemcpyKind kind, Stream stream) {
    return cudaMemcpyAsync(dst, src, size, kind, stream);
}
inline Error getLastError() { return cudaGetLastError(); }

inline MemcpyKind memcpyKind(llaisysMemcpyKind_t kind) {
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
        throw std::invalid_argument("Invalid memcpy kind");
    }
}

inline BlasStatus blasCreate(BlasHandle *handle) { return cublasCreate(handle); }
inline BlasStatus blasDestroy(BlasHandle handle) { return cublasDestroy(handle); }
inline BlasStatus blasSetStream(BlasHandle handle, Stream stream) { return cublasSetStream(handle, stream); }
inline const char *blasStatusString(BlasStatus status) {
    switch (status) {
    case CUBLAS_STATUS_SUCCESS:
        return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED:
        return "not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED:
        return "allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE:
        return "invalid value";
    case CUBLAS_STATUS_ARCH_MISMATCH:
        return "architecture mismatch";
    case CUBLAS_STATUS_MAPPING_ERROR:
        return "mapping error";
    case CUBLAS_STATUS_EXECUTION_FAILED:
        return "execution failed";
    case CUBLAS_STATUS_INTERNAL_ERROR:
        return "internal error";
    case CUBLAS_STATUS_NOT_SUPPORTED:
        return "not supported";
    default:
        return "unknown cuBLAS error";
    }
}
inline BlasDataType blasDataType(llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return CUDA_R_32F;
    case LLAISYS_DTYPE_F16:
        return CUDA_R_16F;
    case LLAISYS_DTYPE_BF16:
        return CUDA_R_16BF;
    default:
        throw std::invalid_argument("Unsupported BLAS data type");
    }
}
inline BlasStatus blasGemm(BlasHandle handle, int m, int n, int k,
                           const void *a, int lda, const void *b, int ldb,
                           void *c, int ldc, BlasDataType dtype) {
#if CUBLAS_VERSION >= 11000
    constexpr auto compute_type = CUBLAS_COMPUTE_32F;
#else
    constexpr auto compute_type = CUDA_R_32F;
#endif
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                        &alpha, a, dtype, lda, b, dtype, ldb,
                        &beta, c, dtype, ldc, compute_type,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
#endif

inline Stream stream(llaisysStream_t value) { return reinterpret_cast<Stream>(value); }

inline void check(Error status, const char *operation, const char *file, int line) {
    if (status == SUCCESS) {
        return;
    }
    std::ostringstream message;
    message << operation << " failed at " << file << ':' << line << ": " << errorString(status);
    throw std::runtime_error(message.str());
}

inline void checkBlas(BlasStatus status, const char *operation, const char *file, int line) {
    if (status == BLAS_SUCCESS) {
        return;
    }
    std::ostringstream message;
    message << operation << " failed at " << file << ':' << line << ": " << blasStatusString(status);
    throw std::runtime_error(message.str());
}

} // namespace llaisys::device::nvidia::gpu

#define LLAISYS_GPU_CHECK(operation) \
    ::llaisys::device::nvidia::gpu::check((operation), #operation, __FILE__, __LINE__)
#define LLAISYS_GPU_BLAS_CHECK(operation) \
    ::llaisys::device::nvidia::gpu::checkBlas((operation), #operation, __FILE__, __LINE__)
#define LLAISYS_GPU_KERNEL_CHECK() LLAISYS_GPU_CHECK(::llaisys::device::nvidia::gpu::getLastError())
