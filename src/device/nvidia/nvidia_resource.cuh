#pragma once

#include "../device_resource.hpp"
#include "nvidia_common.cuh"

namespace llaisys::device::nvidia {
class Resource : public llaisys::device::DeviceResource {
private:
    gpu::BlasHandle _blas_handle;

public:
    explicit Resource(int device_id);
    ~Resource();

    gpu::BlasHandle blasHandle(llaisysStream_t stream);
};

Resource &resource(int device_id);
} // namespace llaisys::device::nvidia
