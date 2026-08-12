#include "swiglu_cpu.hpp"
#include "../../cpu_common.hpp"
#include <cmath>

namespace llaisys::ops::cpu {
namespace {

// SwiGLU: out = up * gate * sigmoid(gate)。含 exp，统一走 float 计算
template <typename T>
void swiglu_(std::byte *out, const std::byte *gate, const std::byte *up, size_t numel) {
    T *o = reinterpret_cast<T *>(out);
    const T *g = reinterpret_cast<const T *>(gate);
    const T *u = reinterpret_cast<const T *>(up);
    for (size_t i = 0; i < numel; i++) {
        float gf = toFloat(g[i]);
        o[i] = fromFloat<T>(toFloat(u[i]) * (gf / (1.0f + std::exp(-gf))));
    }
}

} // namespace

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    CPU_DISPATCH(type, swiglu_, out, gate, up, numel);
}

} // namespace llaisys::ops::cpu
