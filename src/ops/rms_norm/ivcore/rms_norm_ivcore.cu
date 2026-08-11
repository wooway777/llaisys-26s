#include "rms_norm_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/rms_norm_nvidia.hpp"

namespace llaisys::ops::ivcore {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t dim, float eps) {
    nvidia::rms_norm(out, in, weight, type, rows, dim, eps);
}
} // namespace llaisys::ops::ivcore
