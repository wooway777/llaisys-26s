// 作业4（国产卡部分）：CoreX 错误检查宏。
// 天垓 CoreX SDK 是 CUDA 兼容的，所有 cuda* 调用返回值都要检查。
// 出错时抛异常并带上文件/行号，方便在测试里定位。
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define COREX_CHECK(call)                                                       \
    do {                                                                        \
        const cudaError_t status_ = (call);                                     \
        if (status_ != cudaSuccess) {                                           \
            throw std::runtime_error(                                           \
                std::string("CoreX runtime error at ") + __FILE__ + ":"       \
                + std::to_string(__LINE__) + ": "                             \
                + cudaGetErrorString(status_));                                \
        }                                                                       \
    } while (false)

#define COREX_BLAS_CHECK(call)                                                  \
    do {                                                                        \
        const cublasStatus_t status_ = (call);                                  \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                                 \
            throw std::runtime_error(                                           \
                std::string("CoreX cuBLAS error at ") + __FILE__ + ":"        \
                + std::to_string(__LINE__) + ": status "                       \
                + std::to_string(static_cast<int>(status_)));                   \
        }                                                                       \
    } while (false)
