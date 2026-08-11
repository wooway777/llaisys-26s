#include "linear_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/linear_nvidia.hpp"

namespace llaisys::ops::ivcore {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t m, size_t k, size_t n) {
    nvidia::linear(out, in, weight, bias, type, m, k, n);
}
} // namespace llaisys::ops::ivcore
