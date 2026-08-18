#include "maca_resource.hpp"

namespace llaisys::device::maca {

Resource::Resource(int device_id) : llaisys::device::DeviceResource(LLAISYS_DEVICE_MACA, device_id) {}

Resource::~Resource() = default;

} // namespace llaisys::device::maca
