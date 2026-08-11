#include "rms_norm_nvidia.cuh"
#include "../../nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void rmsNormKernel(T *out, const T *in, const T *weight, size_t num_rows, size_t hidden_size, float eps) {
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float sum = 0.0f;
        for (size_t j = 0; j < hidden_size; ++j) {
            float val = llaisys::ops::nvidia::toFloat(in[row * hidden_size + j]);
            sum += val * val;
        }
        float rms = sqrtf(sum / static_cast<float>(hidden_size) + eps);
        for (size_t j = 0; j < hidden_size; ++j) {
            float val = llaisys::ops::nvidia::toFloat(in[row * hidden_size + j]) / rms *
                        llaisys::ops::nvidia::toFloat(weight[j]);
            out[row * hidden_size + j] = llaisys::ops::nvidia::fromFloat<T>(val);
        }
    }
}

template <typename T>
void launch(T *out, const T *in, const T *weight, size_t num_rows, size_t hidden_size, float eps) {
    int block = 128;
    rmsNormKernel<<<llaisys::ops::nvidia::gridSize(num_rows, block), block>>>(out, in, weight, num_rows, hidden_size, eps);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t num_rows, size_t hidden_size, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), num_rows, hidden_size, eps);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const llaisys::fp16_t *>(weight), num_rows, hidden_size, eps);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const llaisys::bf16_t *>(weight), num_rows, hidden_size, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
