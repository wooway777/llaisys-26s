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
    // A tensor is contiguous if its strides match the expected contiguous strides for its shape.
    // For shape (d0, d1, ..., dn), expected strides are (d1*d2*...*dn, d2*...*dn, ..., dn, 1)
    if (_meta.shape.empty()) {
        return true;
    }
    ptrdiff_t expected_stride = 1;
    for (size_t i = _meta.shape.size(); i > 0; i--) {
        size_t idx = i - 1;
        if (_meta.strides[idx] != expected_stride) {
            return false;
        }
        expected_stride *= static_cast<ptrdiff_t>(_meta.shape[idx]);
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    // Reorder dimensions according to the given order.
    // New shape[i] = old_shape[order[i]]
    // New strides[i] = old_strides[order[i]]
    CHECK_ARGUMENT(order.size() == _meta.shape.size(),
                   "Permute order must have the same number of dimensions as the tensor.");

    std::vector<size_t> new_shape(_meta.shape.size());
    std::vector<ptrdiff_t> new_strides(_meta.strides.size());
    for (size_t i = 0; i < order.size(); i++) {
        CHECK_ARGUMENT(order[i] < _meta.shape.size(),
                       "Permute order contains invalid dimension index.");
        new_shape[i] = _meta.shape[order[i]];
        new_strides[i] = _meta.strides[order[i]];
    }

    TensorMeta new_meta{_meta.dtype, new_shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    // Reshape the tensor without data movement.
    // Must check that total number of elements matches and the reshape is compatible.
    size_t new_numel = 1;
    for (auto s : shape) {
        new_numel *= s;
    }
    CHECK_ARGUMENT(new_numel == numel(), "View shape must have the same number of elements as the original tensor.");

    // Compute new strides for the view
    std::vector<ptrdiff_t> new_strides(shape.size());

    if (isContiguous()) {
        // For contiguous tensors, compute standard contiguous strides for the new shape
        ptrdiff_t stride = 1;
        for (size_t i = shape.size(); i > 0; i--) {
            new_strides[i - 1] = stride;
            stride *= static_cast<ptrdiff_t>(shape[i - 1]);
        }
    } else {
        // For non-contiguous tensors, we need to check if the reshape is valid.
        // We can only merge/split contiguous groups of dimensions.
        // Strategy: walk through both old and new shapes, checking that
        // contiguous groups can be merged/split.

        // Find contiguous groups in the old tensor
        // A group of dimensions [i, i+1, ..., j] is contiguous if:
        //   strides[j] == 1 and strides[k] == strides[k+1] * shape[k+1] for k in [i, j-1]
        // We start from the innermost dimension and work outward.

        size_t old_idx = _meta.shape.size() - 1;
        size_t new_idx = shape.size() - 1;

        // Track the current contiguous group size and stride
        ptrdiff_t contiguous_size = 1;
        ptrdiff_t contiguous_stride = _meta.strides[old_idx];

        while (true) {
            // Check if the current old dimension is part of the current contiguous group
            if (old_idx > 0 && _meta.strides[old_idx - 1] == _meta.strides[old_idx] * static_cast<ptrdiff_t>(_meta.shape[old_idx])) {
                // The previous dimension is contiguous with the current one
                contiguous_size *= _meta.shape[old_idx];
                old_idx--;
            } else {
                // The current contiguous group ends here
                contiguous_size *= _meta.shape[old_idx];

                // Now assign strides to new dimensions that fit within this contiguous group
                ptrdiff_t remaining_size = contiguous_size;

                while (new_idx > 0 && remaining_size > 1) {
                    new_strides[new_idx] = contiguous_stride;
                    remaining_size /= shape[new_idx];
                    contiguous_stride *= static_cast<ptrdiff_t>(shape[new_idx]);
                    if (new_idx == 0) break;
                    new_idx--;
                }

                // Handle the first dimension of the new group
                new_strides[new_idx] = contiguous_stride;

                if (old_idx == 0 && new_idx == 0) {
                    break;
                }

                if (new_idx == 0) {
                    // Still have old dimensions to process, but no new dimensions left
                    // This shouldn't happen if total elements match
                    break;
                }

                // Move to next old dimension group
                if (old_idx == 0) break;
                old_idx--;
                contiguous_size = 1;
                contiguous_stride = _meta.strides[old_idx];
                new_idx--;
            }
        }
    }

    TensorMeta new_meta{_meta.dtype, shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    // Slice along a dimension from start (inclusive) to end (exclusive).
    CHECK_ARGUMENT(dim < _meta.shape.size(), "Slice dimension out of range.");
    CHECK_ARGUMENT(start <= end && end <= _meta.shape[dim], "Invalid slice range.");

    std::vector<size_t> new_shape = _meta.shape;
    new_shape[dim] = end - start;

    // Strides remain the same, but offset changes
    size_t new_offset = _offset + start * _meta.strides[dim] * elementSize();

    TensorMeta new_meta{_meta.dtype, new_shape, _meta.strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, new_offset));
}

void Tensor::load(const void *src_) {
    // Load data from host (CPU) memory into the tensor (which may be on a device).
    size_t total_bytes = numel() * elementSize();

    if (deviceType() == LLAISYS_DEVICE_CPU) {
        // For CPU tensors, just memcpy
        std::memcpy(this->data(), src_, total_bytes);
    } else {
        // For device tensors, use the runtime API to copy from host to device
        core::context().setDevice(this->deviceType(), this->deviceId());
        core::context().runtime().api()->memcpy_sync(
            this->data(),
            src_,
            total_bytes,
            LLAISYS_MEMCPY_H2D);
    }
}

tensor_t Tensor::contiguous() const {
    // Create a contiguous copy of the tensor.
    if (isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    // Create a new contiguous tensor with the same shape and dtype
    auto result = Tensor::create(_meta.shape, _meta.dtype, this->deviceType(), this->deviceId());

    // Copy data element by element using the strides
    size_t esize = elementSize();
    size_t n = numel();
    auto &shape = _meta.shape;
    auto &strides = _meta.strides;
    size_t ndim_ = shape.size();

    // Compute multi-dimensional index and copy
    std::vector<size_t> indices(ndim_, 0);
    std::byte *dst = result->data();
    const std::byte *src = this->data();

    for (size_t i = 0; i < n; i++) {
        // Compute the source offset
        ptrdiff_t src_offset = 0;
        for (size_t d = 0; d < ndim_; d++) {
            src_offset += indices[d] * strides[d];
        }
        std::memcpy(dst + i * esize, src + src_offset * esize, esize);

        // Increment indices (like counting in mixed radix)
        for (size_t d = ndim_; d > 0; d--) {
            size_t dd = d - 1;
            indices[dd]++;
            if (indices[dd] < shape[dd]) break;
            indices[dd] = 0;
        }
    }

    return result;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    // Reshape the tensor. If contiguous, use view. Otherwise, make contiguous first.
    if (isContiguous()) {
        return view(shape);
    }
    return contiguous()->view(shape);
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    // Transfer tensor to another device.
    if (device_type == this->deviceType() && (device == -1 || device == this->deviceId())) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    // Create a new tensor on the target device
    auto result = Tensor::create(_meta.shape, _meta.dtype, device_type, device == -1 ? 0 : device);

    // Copy data
    size_t total_bytes = numel() * elementSize();

    if (this->deviceType() == LLAISYS_DEVICE_CPU && device_type == LLAISYS_DEVICE_CPU) {
        std::memcpy(result->data(), this->data(), total_bytes);
    } else {
        core::context().setDevice(device_type, device == -1 ? 0 : device);
        llaisysMemcpyKind_t kind;
        if (this->deviceType() == LLAISYS_DEVICE_CPU) {
            kind = LLAISYS_MEMCPY_H2D;
        } else if (device_type == LLAISYS_DEVICE_CPU) {
            kind = LLAISYS_MEMCPY_D2H;
        } else {
            kind = LLAISYS_MEMCPY_D2D;
        }
        core::context().runtime().api()->memcpy_sync(
            result->data(), this->data(), total_bytes, kind);
    }

    return result;
}

} // namespace llaisys
