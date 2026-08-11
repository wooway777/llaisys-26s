#include "add_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/add_nvidia.hpp"

namespace llaisys::ops::ivcore {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    nvidia::add(c, a, b, type, numel);
}
} // namespace llaisys::ops::ivcore
