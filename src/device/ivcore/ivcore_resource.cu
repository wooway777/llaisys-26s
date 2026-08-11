#include "ivcore_resource.cuh"

namespace llaisys::device::ivcore {

Resource::Resource(int device_id) : llaisys::device::DeviceResource(LLAISYS_DEVICE_IVCORE, device_id) {}

Resource::~Resource() {}

} // namespace llaisys::device::ivcore
