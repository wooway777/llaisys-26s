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
    // 空张量不包含实际数据，可视为连续张量。
    if (this->numel() == 0) {
        return true;
    }

    // 连续张量最内层维度的步长应为 1。
    size_t expected_stride = 1;

    // 从最内层维度向最外层维度检查。
    for (size_t i = this->ndim(); i > 0; --i) {
        const size_t dim = i - 1;

        // 长度为 1 的维度不会影响实际内存布局。
        if (_meta.shape[dim] == 1) {
            continue;
        }

        // 实际步长必须等于连续布局所要求的步长。
        if (_meta.strides[dim] < 0
            || static_cast<size_t>(_meta.strides[dim]) != expected_stride) {
            return false;
        }

        expected_stride *= _meta.shape[dim];
    }

    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    // 排列参数必须包含每一个原始维度。
    CHECK_ARGUMENT(
        order.size() == this->ndim(),
        "order must contain one entry per dimension");

    // 记录已经使用的维度，防止重复排列。
    std::vector<bool> used(this->ndim(), false);
    std::vector<size_t> new_shape(this->ndim());
    std::vector<ptrdiff_t> new_strides(this->ndim());

    for (size_t i = 0; i < order.size(); ++i) {
        const size_t old_dim = order[i];

        // 每个维度都必须有效且只能出现一次。
        CHECK_ARGUMENT(
            old_dim < this->ndim(),
            "permutation dimension is out of range");
        CHECK_ARGUMENT(
            !used[old_dim],
            "permutation dimensions must be unique");

        used[old_dim] = true;

        // 新维度 i 对应原张量的 old_dim 维度。
        new_shape[i] = _meta.shape[old_dim];
        new_strides[i] = _meta.strides[old_dim];
    }

    // 只调整元数据，与原张量共享存储。
    TensorMeta meta{
        _meta.dtype,
        std::move(new_shape),
        std::move(new_strides)};
        
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    // 新旧形状必须包含相同数量的元素。
    size_t new_numel = 1;
    for (const size_t dim : shape) {
        new_numel *= dim;
    }
    CHECK_ARGUMENT(
        new_numel == this->numel(),
        "view shape must preserve the number of elements");

    std::vector<ptrdiff_t> new_strides(shape.size());

    // 空张量没有实际数据，可以使用标准连续步长。
    if (this->numel() == 0) {
        if (shape == _meta.shape) {
            new_strides = _meta.strides;
        } else {
            ptrdiff_t stride = 1;
            for (size_t i = shape.size(); i > 0; --i) {
                new_strides[i - 1] = stride;
                stride *= shape[i - 1] == 0 ? 1 : shape[i - 1];
            }
        }

        TensorMeta meta{_meta.dtype, shape, std::move(new_strides)};
        return std::shared_ptr<Tensor>(
            new Tensor(std::move(meta), _storage, _offset));
    }

    // 标量可以转换为任意只包含一个元素的形状。
    if (_meta.shape.empty()) {
        ptrdiff_t stride = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            new_strides[i - 1] = stride;
            stride *= shape[i - 1];
        }

        TensorMeta meta{_meta.dtype, shape, std::move(new_strides)};
        return std::shared_ptr<Tensor>(
            new Tensor(std::move(meta), _storage, _offset));
    }

    // 从最内层开始，将连续的原始维度划分为内存块。
    ptrdiff_t view_dim = static_cast<ptrdiff_t>(shape.size()) - 1;
    ptrdiff_t chunk_base_stride = _meta.strides.back();
    size_t tensor_elements = 1;
    size_t view_elements = 1;

    for (ptrdiff_t tensor_dim =
             static_cast<ptrdiff_t>(_meta.shape.size()) - 1;
         tensor_dim >= 0;
         --tensor_dim) {
        tensor_elements *= _meta.shape[tensor_dim];

        // 当前维度是一个连续内存块的边界。
        const bool chunk_boundary =
            tensor_dim == 0
            || (_meta.shape[tensor_dim - 1] != 1
                && _meta.strides[tensor_dim - 1]
                       != static_cast<ptrdiff_t>(tensor_elements)
                              * chunk_base_stride);

        if (!chunk_boundary) {
            continue;
        }

        // 将新形状中的维度放入当前连续内存块。
        while (view_dim >= 0
               && (view_elements < tensor_elements
                   || shape[view_dim] == 1)) {
            new_strides[view_dim] =
                static_cast<ptrdiff_t>(view_elements)
                * chunk_base_stride;

            view_elements *= shape[view_dim];
            --view_dim;
        }

        // 新维度不能跨越原张量中的非连续内存间隔。
        CHECK_ARGUMENT(
            view_elements == tensor_elements,
            "view shape is incompatible with tensor strides");

        if (tensor_dim > 0) {
            chunk_base_stride = _meta.strides[tensor_dim - 1];
            tensor_elements = 1;
            view_elements = 1;
        }
    }

    CHECK_ARGUMENT(
        view_dim == -1,
        "view shape is incompatible with tensor strides");

    // 新张量与原张量共享存储，不复制数据。
    TensorMeta meta{_meta.dtype, shape, std::move(new_strides)};
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    // 检查切片维度和索引范围。
    CHECK_ARGUMENT(dim < this->ndim(), "slice dimension is out of range");
    CHECK_ARGUMENT(start <= end, "slice start must not exceed slice end");
    CHECK_ARGUMENT(end <= _meta.shape[dim], "slice end is out of range");
    CHECK_ARGUMENT(_meta.strides[dim] >= 0, "slice does not support negative strides");

    // 切片只改变指定维度的长度，步长保持不变。
    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;

    // stride 使用元素为单位，而 offset 使用字节为单位。
    const size_t new_offset =
        _offset
        + start
              * static_cast<size_t>(_meta.strides[dim])
              * this->elementSize();

    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, new_offset));
}

void Tensor::load(const void *src_) {
    // 计算需要复制的数据总字节数。
    const size_t bytes = this->numel() * this->elementSize();

    // 空张量没有数据需要复制，直接结束函数。
    if (bytes == 0) {
        return;
    }

    // 检查源数据指针是否有效。
    CHECK_ARGUMENT(src_ != nullptr, "source pointer must not be null");

    // 切换到当前张量所在设备对应的运行时环境。
    core::context().setDevice(this->deviceType(), this->deviceId());

    // 将数据从主机内存复制到张量所在的设备内存。
    core::context().runtime().api()->memcpy_sync(
        this->data(),
        src_,
        bytes,
        LLAISYS_MEMCPY_H2D);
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
