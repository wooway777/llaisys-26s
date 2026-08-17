#include "rearrange_cpu.hpp"

#include <cstring>

namespace llaisys::ops::cpu {
void rearrange(std::byte *out, const std::byte *in, size_t size) {
    std::memcpy(out, in, size);
}
} // namespace llaisys::ops::cpu
