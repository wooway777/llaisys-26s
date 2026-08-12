#include "rms_norm_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每行一个 block，块内线程协作分两遍——
//  ① 各线程累加自己负责元素的平方，原子加到共享变量得到整行平方和
//  ② 每线程归一化自己负责的元素
template <typename T>
__global__ void rms_norm_kernel(const T *x, const T *w, T *out, size_t rows, size_t cols, float eps) {
    size_t row = blockIdx.x;                       // 本 block 负责的行
    if (row >= rows) return;
    const T *xr = x + row * cols;                  // 行起点
    T *orow = out + row * cols;

    __shared__ float ssum;                         // 共享变量：整行平方和
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();                               // 等初始化完成

    float acc = 0.0f;
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = (float)xr[j];
        acc += v * v;
    }
    atomicAdd(&ssum, acc);                         // 各线程的局部和汇总
    __syncthreads();                               // 等所有线程累加完再读

    float rstd = 1.0f / sqrtf(ssum / (float)cols + eps);
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        orow[j] = (T)((float)xr[j] * (float)w[j] * rstd);
    }
}

template <typename T>
void rms_norm_launch(std::byte *out, const std::byte *in, const std::byte *weight, size_t rows, size_t cols, float eps, cudaStream_t stream) {
    rms_norm_kernel<<<(unsigned)rows, 128, 0, stream>>>(reinterpret_cast<const T *>(in),
                                                        reinterpret_cast<const T *>(weight),
                                                        reinterpret_cast<T *>(out), rows, cols, eps);
}

} // namespace

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t cols, float eps, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, rms_norm_launch, out, in, weight, rows, cols, eps, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia
