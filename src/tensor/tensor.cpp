#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <numeric>
#include <sstream>

namespace llaisys {

Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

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

bool Tensor::isContiguous() const {
    // TO_BE_IMPLEMENTED();
    // 任务-1.2: 检查张量是否是连续的。
    //查看张量的元数据（形状和步幅）来确定它是否是连续的。
    //如果张量是连续的，返回true，否则返回false。

    const auto &shape = _meta.shape;
    const auto &strides = _meta.strides;

    // 如果张量没有维度（即是标量），则它被认为是连续的
    if (shape.empty()) {
        return true;
    }

    // 从最后一维开始检查步幅是否符合连续性要求，期望的stride 初始值为1；
    ptrdiff_t expected_stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i>=0; --i){
        // 跳过size=1的维度， 因为他们不影响连续性
        if (shape[i] != 1) {
            // 检查当前维度的stride是否等于期望值
            if (strides[i] != expected_stride) {
                return false; // 如果不匹配，说明不是连续的
            }
            // 更新下一位的期望stride：当前维度的size乘以当前的stride
            expected_stride *= static_cast<ptrdiff_t>(shape[i]);
        }
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    //TO_BE_IMPLEMENTED();
    // 任务-1.4: 创建一个新的张量，具有相同的数据但不同的维度顺序。
    //查看张量的元数据（形状和步幅）来创建一个新的张量。
    //确保新维度顺序与原始张量的维度数量匹配。
    const size_t ndims = _meta.shape.size();

    CHECK_ARGUMENT(order.size() == ndims, "permute: order size does not match tensor dimensions");

    // valid order
    std::vector<bool> seen(ndims, false);
    for (size_t idx:order) {
        CHECK_ARGUMENT(idx < ndims, "permute: order index out of range");
        CHECK_ARGUMENT(!seen[idx], "permute: duplicate index in order");
        seen[idx] = true;
    }

    // build new meta
    TensorMeta new_meta;
    new_meta.dtype = _meta.dtype;
    new_meta.shape.resize(ndims);
    new_meta.strides.resize(ndims);

    for (size_t i = 0; i < ndims; i++) {
        new_meta.shape[i] = _meta.shape[order[i]];
        new_meta.strides[i] = _meta.strides[order[i]];
    }

    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    // TO_BE_IMPLEMENTED();
    // return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
    // 任务-1.3: 创建一个新的张量视图，具有相同的数据但不同的形状。
    //查看张量的元数据（形状和步幅）来创建一个新的张量视图。
    //确保新形状与原始张量的元素数量匹配。

    size_t new_numel = 1;
    for (size_t s:shape) {
        new_numel *= s;
    }
    CHECK_ARGUMENT(new_numel == numel(), "view: new shape does not match tensor elements");
    CHECK_ARGUMENT(isContiguous(), "view: tensor is not contiguous, cannot create view");

    // build new meta
    TensorMeta new_meta;
    new_meta.dtype = _meta.dtype;
    new_meta.shape = shape;

    // calcluate strides (Tensor::create)
    size_t ndim_ = shape.size();
    new_meta.strides.resize(ndim_);
    size_t stride = 1;
    for (size_t i = 1; i <= ndim_; i++) {
        new_meta.strides[ndim_ - i] = stride;
        stride *= shape[ndim_ - i];
    }
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    //TO_BE_IMPLEMENTED();
    // 任务-1.5: 创建一个新的张量，表示原始张量在指定维度上的切片。
    //查看张量的元数据（形状和步幅）来创建一个新的张量。
    //确保切片范围在原始张量的维度范围内。

    // valid diemension and range
    CHECK_ARGUMENT(dim < _meta.shape.size(), "slice: dim out of range");
    CHECK_ARGUMENT(start < end, "slice: start must be less than end");
    CHECK_ARGUMENT(end <= _meta.shape[dim], "slice: exceeds dimension size");

    // copy meta and revise shape and offset
    TensorMeta new_meta = _meta;
    new_meta.shape[dim] = end - start;

    // calculate new offset
    // strides are in elements, so multiply by element size to get byte offset
    // start  * srides[dim] * each_element_size
    size_t new_offset = _offset + start * static_cast<size_t>(_meta.strides[dim]) * elementSize();

   //return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
   return std::shared_ptr<Tensor>(new Tensor(new_meta,_storage, new_offset));
}

void Tensor::load(const void *src_) {
    //TO_BE_IMPLEMENTED();
    // 任务-1.1: 将主机（cpu）数据加载到张量（可以在设备上）。
    //查看构造函数了解如何获取当前设备上下文的运行时API，并执行从主机到设备的内存复制。
   
    //std::cerr << "[DEBUG] enter Tensor::load,src=" << src_ << std::endl;
    CHECK_ARGUMENT(src_ != nullptr, "load: src is null");
    //std::cerr << "[DEBUG] after CHECK_ARGUMENT,src=" << std::endl;

    void *dst = data();
    size_t size = numel() * elementSize();
    //std::cout << "[DEBUG] Tensor::load: dst=" << dst << ", size=" << size << std::endl;
    //std::cout << "memcpy_sync: " << size << " bytes" << std::endl;
    //std::cout << "memcpy_sync: " << deviceType() << " device id: " << deviceId() << std::endl;

    core::context().setDevice(deviceType(), deviceId());
    auto api = core::context().runtime().api();
    
    //std::cerr << "[DEBUG] api=" << api << " deviceType=" << deviceType() << std::endl;
    api->memcpy_sync(dst, src_, size, LLAISYS_MEMCPY_H2D);
    api->device_synchronize();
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
