#include "linear_metax.hpp"

#include "../../metax/common.hpp"

#include <mcblas/mcblas.h>

namespace llaisys::ops::metax {

static void checkMcblas(mcblasStatus_t status, const char *expr) {
    if (status != MCBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("MCBLAS error from ") + expr + ": status=" +
            std::to_string(static_cast<int>(status)));
    }
}

#define LLAISYS_MCBLAS_CHECK(expr) checkMcblas((expr), #expr)

__global__ void addBiasKernel(
    std::byte *out,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t out_features) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * out_features;
    if (i >= total) {
        return;
    }

    size_t out_col = i % out_features;
    float v = loadScalar(out, i, dtype);
    float b = loadScalar(bias, out_col, dtype);
    storeScalar(out, i, dtype, v + b);
}

__global__ void linearKernel(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t in_features,
    size_t out_features) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * out_features;
    if (i >= total) {
        return;
    }

    size_t row = i / out_features;
    size_t out_col = i % out_features;

    double acc = 0.0;

    for (size_t k = 0; k < in_features; ++k) {
        double x = static_cast<double>(
            loadScalar(in, row * in_features + k, dtype));
        double w = static_cast<double>(
            loadScalar(weight, out_col * in_features + k, dtype));
        acc += x * w;
    }

    if (bias != nullptr) {
        acc += static_cast<double>(loadScalar(bias, out_col, dtype));
    }

    storeScalar(out, i, dtype, static_cast<float>(acc));
}

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t in_features,
    size_t out_features,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    if (dtype == LLAISYS_DTYPE_F32) {
        mcblasHandle_t handle = nullptr;
        LLAISYS_MCBLAS_CHECK(mcblasCreate(&handle));
        LLAISYS_MCBLAS_CHECK(mcblasSetStream(handle, toMcStream(stream)));
        LLAISYS_MCBLAS_CHECK(mcblasSetMathMode(handle, MCBLAS_TF32_TENSOR_OP_MATH));

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Row-major out[m, out_features] is column-major C[out_features, m].
        // weight[out_features, in_features] row-major is column-major
        // A[in_features, out_features], so use A^T.
        LLAISYS_MCBLAS_CHECK(mcblasSgemm(
            handle,
            MCBLAS_OP_T,
            MCBLAS_OP_N,
            static_cast<int>(out_features),
            static_cast<int>(m),
            static_cast<int>(in_features),
            &alpha,
            reinterpret_cast<const float *>(weight),
            static_cast<int>(in_features),
            reinterpret_cast<const float *>(in),
            static_cast<int>(in_features),
            &beta,
            reinterpret_cast<float *>(out),
            static_cast<int>(out_features)));

        if (bias != nullptr) {
            int threads = 256;
            size_t total = m * out_features;
            addBiasKernel<<<blocksFor(total, threads), threads, 0, toMcStream(stream)>>>(
                out, bias, dtype, m, out_features);
            LLAISYS_MC_CHECK(mcGetLastError());
        }

        LLAISYS_MC_CHECK(mcStreamSynchronize(toMcStream(stream)));
        LLAISYS_MCBLAS_CHECK(mcblasDestroy(handle));
        return;
    }

    size_t total = m * out_features;
    int threads = 256;
    linearKernel<<<blocksFor(total, threads), threads, 0, toMcStream(stream)>>>(
        out, in, weight, bias, dtype, m, in_features, out_features);
    LLAISYS_MC_CHECK(mcGetLastError());
    LLAISYS_MC_CHECK(mcStreamSynchronize(toMcStream(stream)));
}

} // namespace llaisys::ops::metax
