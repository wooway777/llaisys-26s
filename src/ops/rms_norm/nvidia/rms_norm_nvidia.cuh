#pragma once
#include "llaisys.h"
#include <cstddef>
namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              float eps, llaisysDataType_t type, size_t M, size_t N,
              llaisysStream_t stream);
}
