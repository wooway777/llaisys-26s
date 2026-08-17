#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <memory>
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
    return _storage->memory() + _offset * this->elementSize();
}

const std::byte *Tensor::data() const {
    return _storage->memory() + _offset * this->elementSize();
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
    auto strides = this->strides();
    auto shape = this->shape();
    size_t expected = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        if (strides[i - 1] != static_cast<ptrdiff_t>(expected))
            return false;
        expected *= shape[i - 1];
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    ASSERT(order.size() == this->ndim(), "permute() order must match tensor ndim");

    TensorMeta meta;
    meta.dtype = _meta.dtype;
    meta.shape.resize(order.size());
    meta.strides.resize(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        meta.shape[i] = _meta.shape[order[i]];
        meta.strides[i] = _meta.strides[order[i]];
    }

    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    ASSERT(this->isContiguous(), "view() requires a contiguous tensor; call contiguous() first");
    auto total_elems = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    CHECK_ARGUMENT(total_elems == this->numel(), "view() target shape is incompatible with tensor size");

    TensorMeta meta = _meta;
    meta.shape = shape;
    meta.strides = std::vector<ptrdiff_t>(shape.size());
    size_t stride = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        meta.strides[i - 1] = stride;
        stride *= shape[i - 1];
    }

    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    ASSERT(dim < this->ndim(), "slice() dim must be less than tensor ndim");
    ASSERT(end <= this->shape()[dim], "slice() end must not exceed tensor dim size");
    ASSERT(start < end, "slice() start must be less than slice() end");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;

    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset + start * _meta.strides[dim]));
}

void Tensor::load(const void *src_) {
    auto device_type = core::context().runtime().deviceType();
    if (device_type == LLAISYS_DEVICE_CPU){
        std::memcpy(this->data(), src_, this->numel() * this->elementSize());
    }else if (device_type == LLAISYS_DEVICE_NVIDIA){
        core::context().runtime().api()->memcpy_sync(
            this->data(),
            src_,
            this->numel() * this->elementSize(),
            LLAISYS_MEMCPY_H2D);
    }
}

void Tensor::dump(void *dst_) const {
    auto device_type = this->deviceType();
    if (device_type == LLAISYS_DEVICE_CPU) {
        std::memcpy(dst_, this->data(), this->numel() * this->elementSize());
    } else if (device_type == LLAISYS_DEVICE_NVIDIA) {
        core::context().runtime().api()->memcpy_sync(
            dst_,
            this->data(),
            this->numel() * this->elementSize(),
            LLAISYS_MEMCPY_D2H);
    }
}

// 递归遍历 shape 的所有逻辑索引：dst 连续写入，src 按 strides 取值
void gather_contiguous(std::byte *dst,
                       const std::byte *src,
                       const std::vector<size_t> &shape,
                       const std::vector<ptrdiff_t> &strides,
                       size_t elem_size,
                       size_t dim,
                       size_t dst_idx,
                       size_t src_idx) {
    if (dim == shape.size()) {
        std::memcpy(dst + dst_idx * elem_size, src + src_idx * elem_size, elem_size);
        return;
    }
    for (size_t i = 0; i < shape[dim]; ++i) {
        gather_contiguous(dst, src, shape, strides, elem_size,
                          dim + 1,
                          dst_idx * shape[dim] + i,
                          src_idx + i * strides[dim]);
    }
}

tensor_t Tensor::contiguous() const {
    if (this->isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    tensor_t result = create(this->shape(), this->dtype(), this->deviceType(), this->deviceId());

    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        gather_contiguous(result->data(), this->data(), this->shape(), this->strides(),
                          this->elementSize(), 0, 0, 0);
    } else {
        // Device 张量：先整体拷回 CPU，在 CPU 上按 strides gather，再拷回原设备
        auto src_host = create({this->_storage->size()}, LLAISYS_DTYPE_BYTE);
        core::context().runtime().api()->memcpy_sync(
            src_host->data(), this->_storage->memory(), this->_storage->size(), LLAISYS_MEMCPY_D2H);

        auto dst_host = create({this->numel() * this->elementSize()}, LLAISYS_DTYPE_BYTE);
        gather_contiguous(dst_host->data(), src_host->data() + _offset * this->elementSize(),
                          this->shape(), this->strides(), this->elementSize(), 0, 0, 0);

        core::context().runtime().api()->memcpy_sync(
            result->data(), dst_host->data(), this->numel() * this->elementSize(), LLAISYS_MEMCPY_H2D);
    }

    return result;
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
