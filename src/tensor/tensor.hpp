#pragma once
#include "../core/llaisys_core.hpp"

#include <vector>
namespace llaisys {
class Tensor;
using tensor_t = std::shared_ptr<Tensor>;

// === TensorMeta：张量元数据 ===
// shape: 各维度大小，如 (3, 4, 5) 表示 3×4×5
// strides: 每个维度步进一个元素需跳过的元素数，决定内存访问模式
//   行优先连续时：strides[i] = shape[i+1] * strides[i+1]
struct TensorMeta {
    llaisysDataType_t dtype;
    std::vector<size_t> shape;
    std::vector<ptrdiff_t> strides;
};

// === Tensor 类：核心数据结构 ===
// 设计要点：
//   1. _meta + _storage + _offset = 零拷贝变换的基础
//   2. view/permute/slice 修改 _meta（shape/strides）和 _offset，不改 _storage
//   3. 多个 Tensor 可共享同一 _storage（shared_ptr 引用计数）
//   4. _offset 用于 slice：新 Tensor 指向 Storage 中的子区间
class Tensor {
private:
    TensorMeta _meta;
    core::storage_t _storage;
    size_t _offset;
    Tensor(TensorMeta meta, core::storage_t storage, size_t offset = 0);

public:
    static tensor_t create(
        const std::vector<size_t> &shape,
        llaisysDataType_t dtype,
        llaisysDeviceType_t device_type = LLAISYS_DEVICE_CPU,
        int device = 0);
    ~Tensor() = default;
    // Info
    std::byte *data();
    const std::byte *data() const;
    size_t ndim() const;
    const std::vector<size_t> &shape() const;
    const std::vector<ptrdiff_t> &strides() const;
    llaisysDataType_t dtype() const;
    llaisysDeviceType_t deviceType() const;
    int deviceId() const;
    size_t numel() const;
    size_t elementSize() const;

    std::string info() const;
    void debug() const;

    bool isContiguous() const;

    // Meta Transform — 零拷贝变换
    // 不移动数据，只修改 _meta（shape/strides）和 _offset
    // permute: 交换 shape/strides 顺序
    // slice: 增加 _offset + 修改 shape
    // view: 合并/拆分维度（需满足连续性约束）
    tensor_t permute(const std::vector<size_t> &order) const;
    tensor_t slice(size_t dim, size_t start, size_t end) const;
    tensor_t view(const std::vector<size_t> &shape) const;

    // Load data from host memory
    void load(const void *src);

    // Tensor 间拷贝：把 src 的内容拷到 this。
    //   与 load 的区别：load 的 src 是裸 Host 指针（语义 Host→Self），
    //   copyFrom 的 src 是另一个 Tensor，方向由双方设备类型共同决定：
    //     CPU  -> CPU  : H2H
    //     CPU  -> GPU  : H2D
    //     GPU  -> CPU  : D2H  （argmaxLogits 把 GPU 上的 max_idx 拉回 Host 读取）
    //     GPU  -> GPU  : D2D  （forward 里 residual<-hidden、KV cache<-k3）
    //   要求 src 与 this 形状/dtype 一致；slice/view 产生的非连续张量要求
    //   逻辑上连续且字节布局相容（当前实现按 contiguous 处理，按字节一次性拷贝）。
    void copyFrom(const Tensor &src);

    // Challenging features — 涉及数据搬运
    // contiguous: 非连续张量重排为连续（当前为桩代码）
    // reshape: 可能触发数据复制的形状变更
    // to: 跨设备拷贝（如 CPU→NVIDIA）
    tensor_t contiguous() const;
    tensor_t reshape(const std::vector<size_t> &shape) const;
    tensor_t to(llaisysDeviceType_t device_type, int device = -1) const;
};

} // namespace llaisys
