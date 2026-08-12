#include "add_metax.hpp"

#include <mcr/mc_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaisys::ops::metax {

static void checkMc(mcError_t err, const char *expr) {
    if (err != mcSuccess) {
        const char *msg = mcGetErrorString(err);
        throw std::runtime_error(
            std::string("MXMACA runtime error from ") +
            expr +
            ": " +
            (msg == nullptr ? "unknown" : msg));
    }
}

#define LLAISYS_MC_CHECK(expr) checkMc((expr), #expr)

static void checkSupportedFloatDtype(llaisysDataType_t dtype) {
    if (dtype != LLAISYS_DTYPE_F32
        && dtype != LLAISYS_DTYPE_F16
        && dtype != LLAISYS_DTYPE_BF16) {
        throw std::invalid_argument("METAX add only supports f32/f16/bf16 for now");
    }
}

static int blocksFor(size_t n, int threads) {
    return static_cast<int>((n + threads - 1) / threads);
}

__device__ float bf16ToF32(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    return __uint_as_float(bits);
}

__device__ uint16_t f32ToBf16(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ float loadScalar(
    const std::byte *base,
    size_t idx,
    llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return reinterpret_cast<const float *>(base)[idx];

    case LLAISYS_DTYPE_F16:
        return static_cast<float>(reinterpret_cast<const _Float16 *>(base)[idx]);

    case LLAISYS_DTYPE_BF16:
        return bf16ToF32(reinterpret_cast<const uint16_t *>(base)[idx]);

    default:
        return 0.0f;
    }
}

__device__ void storeScalar(
    std::byte *base,
    size_t idx,
    llaisysDataType_t dtype,
    float value) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        reinterpret_cast<float *>(base)[idx] = value;
        break;

    case LLAISYS_DTYPE_F16:
        reinterpret_cast<_Float16 *>(base)[idx] = static_cast<_Float16>(value);
        break;

    case LLAISYS_DTYPE_BF16:
        reinterpret_cast<uint16_t *>(base)[idx] = f32ToBf16(value);
        break;

    default:
        break;
    }
}

__global__ void addKernel(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    llaisysDataType_t dtype,
    size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= numel) {
        return;
    }

    float av = loadScalar(a, i, dtype);
    float bv = loadScalar(b, i, dtype);

    storeScalar(c, i, dtype, av + bv);
}

void add(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    llaisysDataType_t dtype,
    size_t numel,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    if (numel == 0) {
        return;
    }

    int threads = 256;
    int blocks = blocksFor(numel, threads);

    addKernel<<<blocks, threads, 0, reinterpret_cast<mcStream_t>(stream)>>>(
        c,
        a,
        b,
        dtype,
        numel);

    LLAISYS_MC_CHECK(mcGetLastError());
}

} // namespace llaisys::ops::metax