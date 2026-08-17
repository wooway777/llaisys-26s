#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>

namespace llaisys {

namespace {

size_t shapeNumel(const std::vector<size_t> &shape) {
    size_t numel = 1;
    for (const auto dim : shape) {
        CHECK_ARGUMENT(dim == 0 || numel <= std::numeric_limits<size_t>::max() / dim,
                       "tensor shape is too large");
        numel *= dim;
    }
    return numel;
}

std::vector<ptrdiff_t> contiguousStrides(const std::vector<size_t> &shape) {
    std::vector<ptrdiff_t> strides(shape.size());
    size_t stride = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        CHECK_ARGUMENT(stride <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                       "tensor stride is too large");
        strides[i - 1] = static_cast<ptrdiff_t>(stride);
        const auto dim = shape[i - 1];
        CHECK_ARGUMENT(dim == 0 || stride <= std::numeric_limits<size_t>::max() / dim,
                       "tensor shape is too large");
        stride *= dim;
    }
    return strides;
}

bool isContiguousLayout(const std::vector<size_t> &shape,
                        const std::vector<ptrdiff_t> &strides) {
    if (shape.size() != strides.size()) {
        return false;
    }
    if (shapeNumel(shape) == 0) {
        return true;
    }

    size_t expected_stride = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        const auto dim = shape[i - 1];
        if (dim != 1) {
            if (strides[i - 1] < 0
                || static_cast<size_t>(strides[i - 1]) != expected_stride) {
                return false;
            }
            CHECK_ARGUMENT(expected_stride <= std::numeric_limits<size_t>::max() / dim,
                           "tensor shape is too large");
            expected_stride *= dim;
        }
    }
    return true;
}

// Infer strides for a metadata-only view. The algorithm groups adjacent old
// dimensions into contiguous chunks, then maps complete chunks to the new
// shape. Splitting or merging across a gap in the old layout is rejected.
std::optional<std::vector<ptrdiff_t>> computeViewStrides(
    const std::vector<size_t> &old_shape,
    const std::vector<ptrdiff_t> &old_strides,
    const std::vector<size_t> &new_shape) {
    if (old_shape.size() != old_strides.size()
        || shapeNumel(old_shape) != shapeNumel(new_shape)) {
        return std::nullopt;
    }

    const size_t numel = shapeNumel(old_shape);
    if (numel == 0) {
        if (!isContiguousLayout(old_shape, old_strides)) {
            return std::nullopt;
        }
        return contiguousStrides(new_shape);
    }
    if (old_shape.empty()) {
        return contiguousStrides(new_shape);
    }
    for (const auto stride : old_strides) {
        if (stride < 0) {
            return std::nullopt;
        }
    }

    std::vector<ptrdiff_t> new_strides(new_shape.size());
    ptrdiff_t view_dim = static_cast<ptrdiff_t>(new_shape.size()) - 1;
    size_t chunk_base_stride = static_cast<size_t>(old_strides.back());
    size_t tensor_numel = 1;
    size_t view_numel = 1;

    for (size_t tensor_dim = old_shape.size(); tensor_dim > 0; --tensor_dim) {
        const size_t current_dim = tensor_dim - 1;
        CHECK_ARGUMENT(old_shape[current_dim] == 0
                           || tensor_numel <= std::numeric_limits<size_t>::max()
                                                  / old_shape[current_dim],
                       "tensor shape is too large");
        tensor_numel *= old_shape[current_dim];

        const bool chunk_ends = current_dim == 0
            || (old_shape[current_dim - 1] != 1
                && (chunk_base_stride > std::numeric_limits<size_t>::max() / tensor_numel
                    || static_cast<size_t>(old_strides[current_dim - 1])
                        != tensor_numel * chunk_base_stride));
        if (!chunk_ends) {
            continue;
        }

        while (view_dim >= 0
               && (view_numel < tensor_numel
                   || new_shape[static_cast<size_t>(view_dim)] == 1)) {
            CHECK_ARGUMENT(chunk_base_stride == 0
                               || view_numel
                                      <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())
                                             / chunk_base_stride,
                           "tensor stride is too large");
            new_strides[static_cast<size_t>(view_dim)] =
                static_cast<ptrdiff_t>(view_numel * chunk_base_stride);
            const auto dim = new_shape[static_cast<size_t>(view_dim)];
            CHECK_ARGUMENT(dim == 0 || view_numel <= std::numeric_limits<size_t>::max() / dim,
                           "tensor shape is too large");
            view_numel *= dim;
            --view_dim;
        }

        if (view_numel != tensor_numel) {
            return std::nullopt;
        }
        if (current_dim > 0) {
            chunk_base_stride = static_cast<size_t>(old_strides[current_dim - 1]);
            tensor_numel = 1;
            view_numel = 1;
        }
    }

    if (view_dim != -1) {
        return std::nullopt;
    }
    return new_strides;
}

} // namespace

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
    return isContiguousLayout(_meta.shape, _meta.strides);
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == ndim(), "permutation rank must match tensor rank");

    std::vector<bool> seen(ndim(), false);
    TensorMeta meta{dtype(), std::vector<size_t>(ndim()), std::vector<ptrdiff_t>(ndim())};
    for (size_t i = 0; i < order.size(); ++i) {
        const auto dim = order[i];
        CHECK_ARGUMENT(dim < ndim(), "permutation dimension is out of range");
        CHECK_ARGUMENT(!seen[dim], "permutation dimensions must be unique");
        seen[dim] = true;
        meta.shape[i] = _meta.shape[dim];
        meta.strides[i] = _meta.strides[dim];
    }
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    auto strides = computeViewStrides(_meta.shape, _meta.strides, shape);
    CHECK_ARGUMENT(strides.has_value(),
                   "view shape is incompatible with the tensor's size and strides");

    TensorMeta meta{dtype(), shape, std::move(*strides)};
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < ndim(), "slice dimension is out of range");
    CHECK_ARGUMENT(start <= end, "slice start must not exceed slice end");
    CHECK_ARGUMENT(end <= _meta.shape[dim], "slice end is out of range");
    CHECK_ARGUMENT(_meta.strides[dim] >= 0, "negative strides are not supported");

    const size_t stride = static_cast<size_t>(_meta.strides[dim]);
    CHECK_ARGUMENT(start == 0 || stride <= std::numeric_limits<size_t>::max() / start,
                   "slice offset is too large");
    const size_t element_offset = start * stride;
    CHECK_ARGUMENT(element_offset == 0
                       || elementSize() <= std::numeric_limits<size_t>::max() / element_offset,
                   "slice offset is too large");
    const size_t byte_offset = element_offset * elementSize();
    CHECK_ARGUMENT(_offset <= std::numeric_limits<size_t>::max() - byte_offset,
                   "slice offset is too large");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;
    return std::shared_ptr<Tensor>(
        new Tensor(std::move(meta), _storage, _offset + byte_offset));
}

void Tensor::load(const void *src_) {
    CHECK_ARGUMENT(src_ != nullptr || numel() == 0, "load source must not be null");
    CHECK_ARGUMENT(isContiguous(), "load requires a contiguous destination tensor");
    CHECK_ARGUMENT(numel() == 0
                       || elementSize() <= std::numeric_limits<size_t>::max() / numel(),
                   "tensor byte size is too large");

    const size_t size = numel() * elementSize();
    if (size == 0) {
        return;
    }
    if (_storage->isHost()) {
        std::memcpy(data(), src_, size);
        return;
    }

    core::context().setDevice(deviceType(), deviceId());
    core::context().runtime().api()->memcpy_sync(
        data(), src_, size, LLAISYS_MEMCPY_H2D);
}

tensor_t Tensor::contiguous() const {
    if (isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    auto result = Tensor::create(shape(), dtype(), deviceType(), deviceId());
    if (numel() == 0) {
        return result;
    }

    const size_t element_size = elementSize();
    const bool cpu = deviceType() == LLAISYS_DEVICE_CPU;
    const LlaisysRuntimeAPI *api = nullptr;
    if (!cpu) {
        core::context().setDevice(deviceType(), deviceId());
        api = core::context().runtime().api();
    }

    std::function<void(size_t, size_t, size_t)> copy;
    copy = [&](size_t dim, size_t source_index, size_t destination_index) {
        if (dim == ndim()) {
            auto *destination = result->data() + destination_index * element_size;
            const auto *source = data() + source_index * element_size;
            if (cpu) {
                std::memcpy(destination, source, element_size);
            } else {
                api->memcpy_sync(destination, source, element_size, LLAISYS_MEMCPY_D2D);
            }
            return;
        }

        for (size_t i = 0; i < shape()[dim]; ++i) {
            copy(dim + 1,
                 source_index + i * static_cast<size_t>(strides()[dim]),
                 destination_index + i * static_cast<size_t>(result->strides()[dim]));
        }
    };
    copy(0, 0, 0);
    return result;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    CHECK_ARGUMENT(shapeNumel(shape) == numel(),
                   "reshape shape does not match number of elements");
    if (computeViewStrides(_meta.shape, _meta.strides, shape).has_value()) {
        return view(shape);
    }
    return contiguous()->view(shape);
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    if (!isContiguous()) {
        return contiguous()->to(device_type, device);
    }

    if (device < 0) {
        device = device_type == LLAISYS_DEVICE_CPU ? 0 : deviceId();
    }
    CHECK_ARGUMENT(device >= 0, "target device ID must be non-negative");

    if (deviceType() == device_type && deviceId() == device) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    // Select the target before allocation. In particular, this prevents a
    // CPU result requested from an active GPU context from being tagged as a
    // GPU-owned pinned-host allocation.
    core::context().setDevice(device_type, device);
    auto result = Tensor::create(shape(), dtype(), device_type, device);
    const size_t bytes = numel() * elementSize();
    if (bytes == 0) {
        return result;
    }

    if (deviceType() == LLAISYS_DEVICE_CPU) {
        core::context().setDevice(device_type, device);
        core::context().runtime().api()->memcpy_sync(
            result->data(), data(), bytes, LLAISYS_MEMCPY_H2D);
    } else if (device_type == LLAISYS_DEVICE_CPU) {
        core::context().setDevice(deviceType(), deviceId());
        core::context().runtime().api()->memcpy_sync(
            result->data(), data(), bytes, LLAISYS_MEMCPY_D2H);
    } else {
        core::context().setDevice(device_type, device);
        core::context().runtime().api()->memcpy_sync(
            result->data(), data(), bytes, LLAISYS_MEMCPY_D2D);
    }
    return result;
}

} // namespace llaisys
