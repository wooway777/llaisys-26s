#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void addKernel(T *out, const T *a, const T *b, size_t numel) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < numel) {
        gpuStoreValue(out, index, gpuLoad(a[index]) + gpuLoad(b[index]));
    }
}

template <typename T>
void launchAdd(std::byte *out, const std::byte *a, const std::byte *b,
               size_t numel, llaisysStream_t stream) {
    addKernel<<<gpuCeilDiv(numel, GPU_BLOCK_SIZE), GPU_BLOCK_SIZE, 0,
                llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(a),
        reinterpret_cast<const T *>(b), numel);
}

void add(std::byte *out, const std::byte *a, const std::byte *b,
         llaisysDataType_t dtype, size_t numel, llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchAdd<float>(out, a, b, numel, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchAdd<llaisys::fp16_t>(out, a, b, numel, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchAdd<llaisys::bf16_t>(out, a, b, numel, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia
