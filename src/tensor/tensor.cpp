#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <numeric>
#include <sstream>

namespace llaisys {

Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

// ============ Tensor 工厂：create 与 strides 计算 ============
// 创建时自动计算行优先（row-major）连续 strides
// 策略：如果目标设备非 CPU 且当前激活设备是 CPU，使用当前 Runtime 分配 HostStorage
//       否则 setDevice 到目标设备并在其上分配 DeviceStorage
tensor_t Tensor::create(const std::vector<size_t> &shape,
                        llaisysDataType_t dtype,
                        llaisysDeviceType_t device_type,
                        int device) {
    size_t ndim_ = shape.size();
    std::vector<ptrdiff_t> strides(ndim_);
    size_t stride = 1;
    for (size_t i = 1; i <= ndim_; i++) {
        strides[ndim_ - i] = stride;
        stride *= shape[ndim_ - i];
    }
    TensorMeta meta{dtype, shape, strides};
    size_t total_elems = stride;
    size_t dtype_size = utils::dsize(dtype);

    //  左边的 device_type = 参数。这是你（调用者）希望 Tensor 建在哪块设备。它是被传进来的。
    //  右边的 core::context().runtime().deviceType() = 当前激活的设备。
    //  这是"这个 CPU 线程此刻正在操作哪块设备"，由 _current_runtime 决定。
    //  host 内存不依赖任何设备，任何 runtime 都能分配。
    if (device_type == LLAISYS_DEVICE_CPU && core::context().runtime().deviceType() != LLAISYS_DEVICE_CPU) {
        auto storage = core::context().runtime().allocateHostStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    } else {
        core::context().setDevice(device_type, device);
        auto storage = core::context().runtime().allocateDeviceStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    }
}

std::byte *Tensor::data() {
    return _storage->memory() + _offset;
}

const std::byte *Tensor::data() const {
    return _storage->memory() + _offset;
}

size_t Tensor::ndim() const {
    return _meta.shape.size();
}

const std::vector<size_t> &Tensor::shape() const {
    return _meta.shape;
}

const std::vector<ptrdiff_t> &Tensor::strides() const {
    return _meta.strides;
}

llaisysDataType_t Tensor::dtype() const {
    return _meta.dtype;
}

llaisysDeviceType_t Tensor::deviceType() const {
    return _storage->deviceType();
}

int Tensor::deviceId() const {
    return _storage->deviceId();
}

size_t Tensor::numel() const {
    return std::accumulate(_meta.shape.begin(), _meta.shape.end(), size_t(1), std::multiplies<size_t>());
}

size_t Tensor::elementSize() const {
    return utils::dsize(_meta.dtype);
}

std::string Tensor::info() const {
    std::stringstream ss;

    ss << "Tensor: "
       << "shape[ ";
    for (auto s : this->shape()) {
        ss << s << " ";
    }
    ss << "] strides[ ";
    for (auto s : this->strides()) {
        ss << s << " ";
    }
    ss << "] dtype=" << this->dtype();

    return ss.str();
}

template <typename T>
void print_data(const T *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, size_t dim) {
    if (dim == shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            if constexpr (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) {
                std::cout << utils::cast<float>(data[i * strides[dim]]) << " ";
            } else {
                std::cout << data[i * strides[dim]] << " ";
            }
        }
        std::cout << std::endl;
    } else if (dim < shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            print_data(data + i * strides[dim], shape, strides, dim + 1);
        }
    }
}

void debug_print(const std::byte *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:
        return print_data(reinterpret_cast<const char *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BOOL:
        return print_data(reinterpret_cast<const bool *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I8:
        return print_data(reinterpret_cast<const int8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I16:
        return print_data(reinterpret_cast<const int16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I32:
        return print_data(reinterpret_cast<const int32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I64:
        return print_data(reinterpret_cast<const int64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U8:
        return print_data(reinterpret_cast<const uint8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U16:
        return print_data(reinterpret_cast<const uint16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U32:
        return print_data(reinterpret_cast<const uint32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U64:
        return print_data(reinterpret_cast<const uint64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F16:
        return print_data(reinterpret_cast<const fp16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F32:
        return print_data(reinterpret_cast<const float *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F64:
        return print_data(reinterpret_cast<const double *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BF16:
        return print_data(reinterpret_cast<const bf16_t *>(data), shape, strides, 0);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

void Tensor::debug() const {
    core::context().setDevice(this->deviceType(), this->deviceId());
    core::context().runtime().api()->device_synchronize();
    std::cout << this->info() << std::endl;
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        debug_print(this->data(), this->shape(), this->strides(), this->dtype());
    } else {
        auto tmp_tensor = create({this->_storage->size()}, this->dtype());
        core::context().runtime().api()->memcpy_sync(
            tmp_tensor->data(),
            this->data(),
            this->numel() * this->elementSize(),
            LLAISYS_MEMCPY_D2H);
        debug_print(tmp_tensor->data(), this->shape(), this->strides(), this->dtype());
    }
}

// ============ 惰性变换 ============
// view / permute / slice 目前均为桩代码
//   view:    检查新 shape 与旧 shape 元素总数一致且连续性兼容，修改 shape/strides
//   permute: 根据 order 重排 strides 和 shape，不检查连续性（允许非连续结果）
//   slice:   修改 shape[dim] = end-start，增加 offset 

// ============ 数据搬运操作 ============
// load: 从主机内存拷贝数据到张量所在设备（需要查 Runtime API 做 memcpy）
// contiguous: 非连续张量重排为连续布局，分配新 Storage 并拷贝
// reshape: 与 view 不同，reshape 不要求连续性兼容——可能触发全量拷贝
// to: 跨设备拷贝（CPU→NVIDIA 或反之），分配目标设备 Storage 并 memcpy

bool Tensor::isContiguous() const {
    ptrdiff_t expected_stride = 1;
    size_t ndim = this->ndim();
    for(size_t i = 1; i <= ndim; i++) {
        if(this->strides()[ndim - i] != expected_stride) {
            return false;
        }
        expected_stride *= this->shape()[ndim - i];
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    //order 必须是0~ndim-1的一个排列
    auto is_perm = [](const std::vector<size_t>& order, size_t ndim) {
        std::vector<bool> seen(ndim, false);
        for(size_t i = 0; i < order.size(); i++) {
            if(order[i] >= ndim || seen[order[i]]) {
                return false;
            }
            seen[order[i]] = true;
        }
        return true;
    };
    if (!is_perm(order, this->ndim())) {
        throw std::invalid_argument("permute: order is not a valid permutation.");
    }
    
    // permute 不依赖连续性：它只重排 meta（shape+strides），不碰数据
    // 即使原张量非连续，permute 也合法——所以这里没有 isContiguous() 守卫
    std::vector<size_t> new_shape(order.size());
    std::vector<ptrdiff_t> new_strides(order.size());
    for(size_t i = 0; i < order.size(); i++) {
        new_shape[i] = this->shape()[order[i]];
        new_strides[i] = this->strides()[order[i]];   // strides 跟着维度一起重排，不重算
    }

    // 结构体初始化说明：
    // {} 花括号：列表/聚合初始化。无自定义构造的POD结构体只能用{}；开启窄转换检查，危险隐式类型转换会编译报错；缺省成员自动零初始化。
    // () 圆括号：专门调用类/结构体的构造函数；裸聚合结构体没有构造函数，直接使用()会编译报错；不做窄转换检查，允许危险隐式转换。
    // 特别注意std::vector坑：v{10,2}是元素列表[10,2]；v(10,2)是10个值为2的元素，二者语义完全不一样。
    TensorMeta new_meta{this->dtype(), new_shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

//const means that the function does not modify the state of the object it is called on.
tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    // std::accumulate(iterator_begin, iterator_end, initial_value, binary_operation),binary_operation: std::multiplies<size_t>()/std::plus<size_t>()
    size_t new_numel = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    size_t old_numel = this->numel();
    if(new_numel != old_numel) {
        throw std::invalid_argument("view: new shape must have the same number of elements as the original tensor.");
    }
    if(!this->isContiguous()) {
        TO_BE_IMPLEMENTED();
    }
    std::vector<ptrdiff_t> new_strides(shape.size());
    size_t stride = 1;
    for (size_t i = 1; i <= shape.size(); i++) {
        new_strides[shape.size() - i] = stride;
        stride *= shape[shape.size() - i];
    }
    // 零拷贝视图操作，不修改原Tensor， 创建全新Tensor实例，共享底层_storage，仅修改新实例的_meta,_offset
    TensorMeta new_meta{this->dtype(), shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

/**
 * @brief 张量分片，惰性零拷贝视图操作，共享底层Storage
 * @param dim 待切片维度
 * @param start 起始下标（左闭）
 * @param end 终止下标（右开）[start, end)
 * @return 新张量视图，复用原存储，仅更新shape与内存偏移
 * @note 实现规则：strides完全继承原张量，用于判断连续性，仅修改目标维度shape、更新_offset
 * @warning 1. 对内层维度切片，生成视图大概率为【非连续张量】
 *           产生折叠步长(folded-strides)，逻辑维度访存跳跃、存在内存空洞；
 *           若算子仅支持连续输入，计算前必须调用 contiguous() 进行内存拷贝。
 *          2. 只有切片最外层维度时，输出视图才有可能维持内存连续。
 *          3. 本接口不自动拷贝内存，拷贝延迟至 contiguous() 调用时触发（惰性拷贝策略）
 */
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    // 维度合法性校验
    if (dim >= ndim()) {
        throw std::invalid_argument("slice: dim exceeds tensor dimension");
    }
    const size_t dim_size = shape()[dim];
    if (start >= end || end > dim_size) {
        throw std::invalid_argument("slice: invalid slice range start/end");
    }

    // 惰性视图：不修改原始meta，复制构造新meta
    std::vector<size_t> new_shape = shape();
    new_shape[dim] = end - start;
    // strides完整保留原张量，切片不改变步长
    std::vector<ptrdiff_t> new_strides = strides();

    // 计算新存储偏移：原偏移 + 起始位置跨度
    //   std::byte *Tensor::data() {                                                                                                                                                      
    //       return _storage->memory() + _offset;   // _offset 是【字节】                                                                                                                 
    //   }
    //   _storage->memory() 是 std::byte *，指针加减的单位是 sizeof(std::byte) = 1 字节。所以这里 _offset 是字节偏移
    // 所以乘上 elementSize()
    size_t new_offset = _offset + static_cast<size_t>(start * new_strides[dim]* this->elementSize());

    TensorMeta new_meta{dtype(), new_shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, new_offset));
}
// Tensor 在 load 之前就已经完整存在了——shape、strides、甚至一块空的内存,都早在 create             
// 时建好了。load 只做一件事：把字节从外面拷进 Tensor 自己那块内存。
void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());
    auto api = core::context().runtime().api();
    api->memcpy_sync(
        this->data(),//load 里你要拷贝的目的地是"这个 Tensor 自己的数据区"，所以最贴切的写法是 this->data()——它会把 offset 算进去
        src_,
        numel()*elementSize(),
        deviceType()==  LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H:LLAISYS_MEMCPY_H2D
    );
}

tensor_t Tensor::contiguous() const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

} // namespace llaisys
