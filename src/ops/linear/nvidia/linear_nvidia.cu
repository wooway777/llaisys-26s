#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"
#include "../../../device/nvidia/nvidia_resource.cuh"

#include <limits>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void addBiasKernel(T *out, const T *bias, size_t numel, size_t out_dim) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < numel) {
        gpuStoreValue(out, index, gpuLoad(out[index]) + gpuLoad(bias[index % out_dim]));
    }
}

template <typename T>
void launchAddBias(std::byte *out, const std::byte *bias, size_t numel,
                   size_t out_dim, llaisysStream_t stream) {
    addBiasKernel<<<gpuCeilDiv(numel, GPU_BLOCK_SIZE), GPU_BLOCK_SIZE, 0,
                    llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(bias), numel, out_dim);
}

void linear(std::byte *out, const std::byte *input, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype, size_t rows,
            size_t inner_dim, size_t out_dim, int device_id, llaisysStream_t stream) {
    CHECK_ARGUMENT(rows <= static_cast<size_t>(std::numeric_limits<int>::max())
                       && inner_dim <= static_cast<size_t>(std::numeric_limits<int>::max())
                       && out_dim <= static_cast<size_t>(std::numeric_limits<int>::max()),
                   "Linear dimensions exceed BLAS integer limits");

    auto &gpu_resource = llaisys::device::nvidia::resource(device_id);
    const auto handle = gpu_resource.blasHandle(stream);
    const auto blas_dtype = llaisys::device::nvidia::gpu::blasDataType(dtype);
    LLAISYS_GPU_BLAS_CHECK(llaisys::device::nvidia::gpu::blasGemm(
        handle, static_cast<int>(out_dim), static_cast<int>(rows),
        static_cast<int>(inner_dim), weight, static_cast<int>(inner_dim),
        input, static_cast<int>(inner_dim), out, static_cast<int>(out_dim),
        blas_dtype));

    if (bias != nullptr) {
        const size_t numel = rows * out_dim;
        switch (dtype) {
        case LLAISYS_DTYPE_F32:
            launchAddBias<float>(out, bias, numel, out_dim, stream);
            break;
        case LLAISYS_DTYPE_F16:
            launchAddBias<llaisys::fp16_t>(out, bias, numel, out_dim, stream);
            break;
        case LLAISYS_DTYPE_BF16:
            launchAddBias<llaisys::bf16_t>(out, bias, numel, out_dim, stream);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
        }
        LLAISYS_GPU_KERNEL_CHECK();
    }
}

} // namespace llaisys::ops::nvidia
