#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void argmaxKernel(int64_t *max_index, T *max_value,
                             const T *values, size_t numel) {
    __shared__ float shared_values[GPU_BLOCK_SIZE];
    __shared__ int64_t shared_indices[GPU_BLOCK_SIZE];

    float local_value = 0.0f;
    int64_t local_index = -1;
    size_t index = threadIdx.x;
    if (index < numel) {
        local_value = gpuLoad(values[index]);
        local_index = static_cast<int64_t>(index);
        index += blockDim.x;
    }
    for (; index < numel; index += blockDim.x) {
        const float value = gpuLoad(values[index]);
        if (value > local_value || (value == local_value && static_cast<int64_t>(index) < local_index)) {
            local_value = value;
            local_index = static_cast<int64_t>(index);
        }
    }
    shared_values[threadIdx.x] = local_value;
    shared_indices[threadIdx.x] = local_index;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value = shared_values[threadIdx.x + stride];
            const int64_t other_index = shared_indices[threadIdx.x + stride];
            if (other_index >= 0
                && (shared_indices[threadIdx.x] < 0
                    || other_value > shared_values[threadIdx.x]
                    || (other_value == shared_values[threadIdx.x]
                        && other_index < shared_indices[threadIdx.x]))) {
                shared_values[threadIdx.x] = other_value;
                shared_indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        max_index[0] = shared_indices[0];
        max_value[0] = gpuStore<T>(shared_values[0]);
    }
}

template <typename T>
void launchArgmax(std::byte *max_index, std::byte *max_value,
                  const std::byte *values, size_t numel, llaisysStream_t stream) {
    argmaxKernel<<<1, GPU_BLOCK_SIZE, 0, llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<int64_t *>(max_index), reinterpret_cast<T *>(max_value),
        reinterpret_cast<const T *>(values), numel);
}

void argmax(std::byte *max_index, std::byte *max_value, const std::byte *values,
            llaisysDataType_t dtype, size_t numel, llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchArgmax<float>(max_index, max_value, values, numel, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchArgmax<llaisys::fp16_t>(max_index, max_value, values, numel, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchArgmax<llaisys::bf16_t>(max_index, max_value, values, numel, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia
