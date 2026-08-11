#pragma once

#include "../device_resource.hpp"

#include <cublas_v2.h>

namespace llaisys::device::iluvatar {
class Resource : public llaisys::device::DeviceResource {
private:
    cublasHandle_t _cublas_handle;

public:
    Resource(int device_id);
    ~Resource();

    cublasHandle_t cublasHandle() const;
};

// 获取当前线程、当前 ILUVATAR 设备对应的资源。
Resource &getResource();

} // namespace llaisys::device::iluvatar
