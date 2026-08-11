#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <utility>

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
    if (strides().empty()) {
        return true;
    }
    ptrdiff_t expected_stride = 1;
    size_t index = strides().size() - 1;
    if (strides()[index] != 1 && shape()[index] != 1) {
        return false;
    }
    while (index > 0) {
        --index;
        expected_stride *= static_cast<ptrdiff_t>(shape()[index + 1]);
        if (shape()[index] == 1) continue;
        if (strides()[index] != expected_stride) return false;
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == ndim(), "Permute: order size must match tensor dimensions.");
    std::vector<bool> seen(ndim(), false);
    for (const auto dim : order) {
        CHECK_ARGUMENT(dim < ndim(), "Permute: dimension is out of range.");
        CHECK_ARGUMENT(!seen[dim], "Permute: dimensions must not be repeated.");
        seen[dim] = true;
    }

    TensorMeta meta = _meta;
    std::vector<size_t> shape(_meta.shape.size());
    std::vector<ptrdiff_t> strides(_meta.strides.size());
    for (size_t i = 0; i < order.size(); i++) {
        shape[i] = _meta.shape[order[i]];
        strides[i] = _meta.strides[order[i]];
    }
    meta.shape = shape;
    meta.strides = strides;
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

std::vector<ptrdiff_t> try_reshape(
    const std::vector<size_t>& old_shape,
    const std::vector<ptrdiff_t>& old_strides,
    const std::vector<size_t>& new_shape
) {
    CHECK_ARGUMENT(old_strides.size() == old_shape.size(), "strides size != shape size");
    CHECK_ARGUMENT(std::accumulate(old_shape.begin(), old_shape.end(), size_t(1), std::multiplies<size_t>())
        == std::accumulate(new_shape.begin(), new_shape.end(), size_t(1), std::multiplies<size_t>()), "old numel != new numel");
    for (const auto size : old_shape)
        CHECK_ARGUMENT(size != 0, "old shape size is 0");
    for (const auto size : new_shape)
        CHECK_ARGUMENT(size != 0, "new shape size is 0");
    
    std::vector<std::pair<size_t, ptrdiff_t>> reduced, chunks;
    for (size_t i = 0; i < old_shape.size(); i++)
        if (old_shape[i] != 1)
            reduced.push_back(std::make_pair(old_shape[i], old_strides[i]));
    if (reduced.empty())
        return std::vector<ptrdiff_t>(new_shape.size(), 1);

    size_t current_chunk_numel = reduced[reduced.size() - 1].first;
    ptrdiff_t current_chunk_stride = reduced[reduced.size() - 1].second;
    for (ptrdiff_t i = static_cast<ptrdiff_t>(reduced.size()) - 2; i >= 0; i--) {
        size_t current_numel = reduced[static_cast<size_t>(i)].first;
        ptrdiff_t current_stride = reduced[static_cast<size_t>(i)].second;
        if (current_stride == static_cast<ptrdiff_t>(current_chunk_numel) * current_chunk_stride) {
            current_chunk_numel *= current_numel;
        } else {
            chunks.push_back(std::make_pair(current_chunk_numel, current_chunk_stride));
            current_chunk_numel = current_numel;
            current_chunk_stride = current_stride;
        }
    }
    chunks.push_back(std::make_pair(current_chunk_numel, current_chunk_stride));

    std::vector<ptrdiff_t> new_strides(new_shape.size(), -1);
    ptrdiff_t index = static_cast<ptrdiff_t>(new_strides.size()) - 1;
    for (const auto &current : chunks) {
        size_t chunk_numel = current.first;
        ptrdiff_t chunk_stride = current.second;
        size_t matched_numel = 1;
        ptrdiff_t matched_stride = chunk_stride;
        while (index >= 0 && (matched_numel < chunk_numel || new_shape[static_cast<size_t>(index)] == 1)) {
            size_t shape_index = static_cast<size_t>(index);
            new_strides[shape_index] = matched_stride;
            matched_numel *= new_shape[shape_index];
            matched_stride *= static_cast<ptrdiff_t>(new_shape[shape_index]);
            index --;
        }
        if (matched_numel != chunk_numel) { EXCEPTION_SHAPE_MISMATCH; }
    }
    if (index != -1) { EXCEPTION_SHAPE_MISMATCH; }
    for (const auto stride : new_strides)
        if (stride == -1) { EXCEPTION_SHAPE_MISMATCH; }
    
    return new_strides;
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    TensorMeta meta = _meta;
    meta.shape = shape;
    meta.strides = try_reshape(_meta.shape, _meta.strides, shape);
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < ndim(), "Slice: dimension is out of range.");
    CHECK_ARGUMENT(start <= end, "Slice: start must not exceed end.");
    CHECK_ARGUMENT(end <= shape()[dim], "Slice: end is out of range.");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;
    size_t offset = _offset + start * (size_t)strides()[dim] * elementSize();
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, offset));
}

void Tensor::load(const void *src_) {
    core::context().setDevice(deviceType(), deviceId());
    core::context().runtime().api()->memcpy_sync(
        data(),
        src_,
        elementSize() * numel(),
        this->deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D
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
