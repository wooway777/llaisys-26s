#include "linear_iluvatar.cuh"

#include "../../../device/iluvatar/iluvatar_resource.cuh"
#include "../../../utils.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>

namespace {

template <typename T>
__global__ void broadcastBiasKernel(
    T *out,
    const T *bias,
    size_t numel,
    size_t out_features) {

    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (index < numel) {
        out[index] = bias[index % out_features];
    }
}

template <typename T>
void launchLinear(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    const std::byte *bias,
    size_t rows,
    size_t in_features,
    size_t out_features,
    cudaDataType_t data_type,
    llaisysStream_t stream) {

    CHECK_ARGUMENT(
        rows <= INT_MAX
            && in_features <= INT_MAX
            && out_features <= INT_MAX,
        "Linear: matrix dimension exceeds cuBLAS limit.");

    if (rows == 0 || out_features == 0) {
        return;
    }

    cudaStream_t cuda_stream =
        reinterpret_cast<cudaStream_t>(stream);

    auto &resource =
        llaisys::device::iluvatar::getResource();

    cublasHandle_t handle = resource.cublasHandle();

    cublasStatus_t status =
        cublasSetStream(handle, cuda_stream);

    ASSERT(
        status == CUBLAS_STATUS_SUCCESS,
        "Failed to set cuBLAS stream.");

    float beta = 0.0f;

    if (bias != nullptr) {
        const size_t output_numel =
            rows * out_features;

        constexpr unsigned int block_size = 256;

        const unsigned int grid_size =
            static_cast<unsigned int>(
                (output_numel + block_size - 1)
                / block_size);

        broadcastBiasKernel<T>
            <<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out),
                reinterpret_cast<const T *>(bias),
                output_numel,
                out_features);

        const cudaError_t kernel_status =
            cudaGetLastError();

        ASSERT(
            kernel_status == cudaSuccess,
            cudaGetErrorString(kernel_status));

        beta = 1.0f;
    }

    const float alpha = 1.0f;

    /*
     * 项目张量使用行主序，cuBLAS 使用列主序。
     *
     * 行主序：
     *     out = input * weight^T
     *
     * 按列主序解释相同内存：
     *     out^T = weight * input^T
     */
    status = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(out_features),
        static_cast<int>(rows),
        static_cast<int>(in_features),
        &alpha,
        weight,
        data_type,
        static_cast<int>(in_features),
        input,
        data_type,
        static_cast<int>(in_features),
        &beta,
        out,
        data_type,
        static_cast<int>(out_features),
        CUDA_R_32F,
        CUBLAS_GEMM_DEFAULT);

    ASSERT(
        status == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed.");
}

} // namespace

namespace llaisys::ops::iluvatar {

void linear(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t rows,
    size_t in_features,
    size_t out_features,
    llaisysStream_t stream) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchLinear<float>(
            out,
            input,
            weight,
            bias,
            rows,
            in_features,
            out_features,
            CUDA_R_32F,
            stream);

    case LLAISYS_DTYPE_F16:
        return launchLinear<__half>(
            out,
            input,
            weight,
            bias,
            rows,
            in_features,
            out_features,
            CUDA_R_16F,
            stream);

    case LLAISYS_DTYPE_BF16:
        return launchLinear<__nv_bfloat16>(
            out,
            input,
            weight,
            bias,
            rows,
            in_features,
            out_features,
            CUDA_R_16BF,
            stream);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar
