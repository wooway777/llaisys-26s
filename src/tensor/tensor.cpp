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

/**
* @brief Checks whether the tensor uses a contiguous row-major layout.
*
* @return `true` if the tensor is contiguous; otherwise, `false`.
*/
bool Tensor::isContiguous() const {
    // The innermost dimension of a contiguous row-major tensor has stride 1.
    ptrdiff_t expected_stride = 1;

    // Walk from the innermost dimension outward. Each stride must equal
    // the product of the sizes of all inner dimensions.
    for (size_t i = _meta.shape.size(); i-- > 0;) {
        if (_meta.strides[i] != expected_stride) {
            return false;
        }

        expected_stride *= static_cast<ptrdiff_t>(_meta.shape[i]);
    }

    return true;
}

/**
* @brief Creates a view with its dimensions reordered.
*
* @param order A permutation of `[0, ndim())` describing the new
*              dimension order.
* @return A tensor that shares storage with this tensor and has permuted
*         shape and stride metadata.
* @throws std::invalid_argument If @p order has the wrong size, contains
*                               an invalid dimension, or contains duplicates.
* @note No tensor data is copied.
*/
tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(
        order.size() == ndim(),
        "Tensor::permute: order must contain exactly one entry per dimension");

    std::vector<bool> visited(ndim(), false);
    TensorMeta meta{_meta.dtype, std::vector<size_t>(ndim()), std::vector<ptrdiff_t>(ndim())};

    for (size_t i = 0; i < order.size(); ++i) {
        const size_t source_dim = order[i];
        CHECK_ARGUMENT(
            source_dim < ndim(),
            "Tensor::permute: dimension index is out of range");
        CHECK_ARGUMENT(
            !visited[source_dim],
            "Tensor::permute: order contains duplicate dimensions");

        visited[source_dim] = true;
        meta.shape[i] = _meta.shape[source_dim];
        meta.strides[i] = _meta.strides[source_dim];
    }

    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

/**
    * @brief Creates a view of this tensor with a different shape.
    *
    * @param shape The requested tensor shape.
    * @return A tensor that shares storage with this tensor and uses a
    *         view-compatible shape and stride.
    * @throws std::invalid_argument If the element count changes or the
    *                               requested view is incompatible with the
    *                               current memory layout.
    * @note No tensor data is copied.
    */
tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    size_t new_numel = 1;
    for (const size_t size : shape) {
        new_numel *= size;
    }
    CHECK_ARGUMENT(
        new_numel == numel(),
        "Tensor::view: new shape must preserve the number of elements");

    std::vector<ptrdiff_t> new_strides(shape.size());

    // Empty tensors and scalars have no observable gaps, so a canonical
    // contiguous stride is valid for every shape with the same element count.
    if (numel() == 0 || ndim() == 0) {
        ptrdiff_t stride = 1;
        for (size_t i = shape.size(); i-- > 0;) {
            new_strides[i] = stride;
            stride *= static_cast<ptrdiff_t>(shape[i]);
        }
    } else {
        ptrdiff_t view_dim = static_cast<ptrdiff_t>(shape.size()) - 1;
        ptrdiff_t chunk_base_stride = _meta.strides.back();
        size_t tensor_chunk_numel = 1;
        size_t view_chunk_numel = 1;

        // Split the original layout into contiguous chunks, then match each
        // chunk against one or more dimensions in the requested shape.
        for (ptrdiff_t tensor_dim = static_cast<ptrdiff_t>(ndim()) - 1;
             tensor_dim >= 0;
             --tensor_dim) {
            tensor_chunk_numel *= _meta.shape[tensor_dim];

            const bool is_chunk_boundary =
                tensor_dim == 0
                || (_meta.shape[tensor_dim - 1] != 1
                    && _meta.strides[tensor_dim - 1]
                           != static_cast<ptrdiff_t>(tensor_chunk_numel) * chunk_base_stride);

            if (!is_chunk_boundary) {
                continue;
            }

            while (view_dim >= 0
                   && (view_chunk_numel < tensor_chunk_numel || shape[view_dim] == 1)) {
                new_strides[view_dim] =
                    static_cast<ptrdiff_t>(view_chunk_numel) * chunk_base_stride;
                view_chunk_numel *= shape[view_dim];
                --view_dim;
            }

            CHECK_ARGUMENT(
                view_chunk_numel == tensor_chunk_numel,
                "Tensor::view: requested shape is incompatible with the current strides");

            if (tensor_dim > 0) {
                chunk_base_stride = _meta.strides[tensor_dim - 1];
                tensor_chunk_numel = 1;
                view_chunk_numel = 1;
            }
        }

        CHECK_ARGUMENT(
            view_dim == -1,
            "Tensor::view: requested shape is incompatible with the current strides");
    }

    TensorMeta meta{_meta.dtype, shape, std::move(new_strides)};
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

/**
    * @brief Creates a view of a half-open slice along one dimension.
    *
    * @param dim Dimension along which to slice.
    * @param start Index of the first included element.
    * @param end Index one past the last included element.
    * @return A tensor representing the range `[start, end)` that shares
    *         storage with this tensor.
    * @throws std::invalid_argument If @p dim is invalid or the slice range
    *                               is out of bounds.
    * @note No tensor data is copied.
    */
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < ndim(), "Tensor::slice: dimension index is out of range");
    CHECK_ARGUMENT(start <= end, "Tensor::slice: start must not be greater than end");
    CHECK_ARGUMENT(end <= _meta.shape[dim], "Tensor::slice: end index is out of range");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;

    const size_t byte_offset =
        start * static_cast<size_t>(_meta.strides[dim]) * elementSize();

    return std::shared_ptr<Tensor>(
        new Tensor(std::move(meta), _storage, _offset + byte_offset));
}


/**
* @brief Copies tensor data from a contiguous host-memory buffer.
*
* Copies exactly `numel() * elementSize()` bytes from @p src into this
* tensor. The source data must use this tensor's data type and contiguous
* row-major layout.
*
* @param src Pointer to a readable host-memory buffer containing at least
*            `numel() * elementSize()` bytes.
*
* @pre @p src must not be null when `numel() != 0`.
* @pre This tensor must be contiguous.
*
* @note The copy completes before this function returns.
*/
void Tensor::load(const void *src) {
    const size_t size_bytes = numel() * elementSize();
    CHECK_ARGUMENT(
        src != nullptr || size_bytes == 0,
        "Tensor::load: src must not be null"
    );
    
    if (size_bytes == 0) {
        return;
    }
    
    ASSERT(
        isContiguous(),
        "Tensor::load: destination tensor must be contiguous"
    );

    core::context().setDevice(deviceType(), deviceId());

    const auto copy_kind =
        deviceType() == LLAISYS_DEVICE_CPU
            ? LLAISYS_MEMCPY_H2H
            : LLAISYS_MEMCPY_H2D;

    core::context().runtime().api()->memcpy_sync(
        data(),
        src,
        size_bytes,
        copy_kind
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
