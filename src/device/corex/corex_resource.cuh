// 作业4（国产卡部分）：CoreX 设备资源。
// 每个(线程, 设备)持有一个 cuBLAS 句柄，linear 算子用它做矩阵乘法。
#pragma once

#include "../device_resource.hpp"

#include <cublas_v2.h>

namespace llaisys::device::corex {

class Resource : public llaisys::device::DeviceResource {
private:
    cublasHandle_t _cublas;

public:
    explicit Resource(int device_id);
    ~Resource();

    // 把句柄绑到当前流的流上再返回（cuBLAS 默认用默认流）
    cublasHandle_t cublas(llaisysStream_t stream);
};

Resource &getResource(int device_id);

} // namespace llaisys::device::corex
