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
    size_t ndim_ = ndim();
    if (ndim_ == 0)
        return true;
    ptrdiff_t expected_stride = 1;
    for (size_t i = 1; i <= ndim_; i++) {
        if (_meta.strides[ndim_ - i] != expected_stride)
            return false;
        expected_stride *= static_cast<ptrdiff_t>(_meta.shape[ndim_ - i]);
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    size_t ndim_ = ndim();
    CHECK_ARGUMENT(order.size() == ndim_, "permute: order must have same number of dims as tensor.");
    TensorMeta new_meta;
    new_meta.dtype = _meta.dtype;
    new_meta.shape.resize(ndim_);
    new_meta.strides.resize(ndim_);
    for (size_t i = 0; i < ndim_; i++) {
        new_meta.shape[i] = _meta.shape[order[i]];
        new_meta.strides[i] = _meta.strides[order[i]];
    }
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    // Check that total number of elements matches
    size_t new_numel = 1;
    for (auto s : shape) new_numel *= s;
    CHECK_ARGUMENT(new_numel == this->numel(), "view: total elements must match.");

    size_t ndim_ = ndim();
    size_t new_ndim = shape.size();

    // If contiguous, simply compute new strides from shape
    if (this->isContiguous()) {
        TensorMeta new_meta;
        new_meta.dtype = _meta.dtype;
        new_meta.shape = shape;
        new_meta.strides.resize(new_ndim);
        size_t stride = 1;
        for (size_t i = 1; i <= new_ndim; i++) {
            new_meta.strides[new_ndim - i] = static_cast<ptrdiff_t>(stride);
            stride *= shape[new_ndim - i];
        }
        return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
    }

    // For non-contiguous tensors: only allow view by merging consecutive
    // old dims that are internally contiguous. No splitting is supported
    // for non-contiguous tensors.
    std::vector<ptrdiff_t> new_strides(new_ndim, 0);
    size_t old_i = 0;

    for (size_t new_i = 0; new_i < new_ndim; new_i++) {
        size_t target = shape[new_i];
        size_t prod = 1;
        size_t group_start = old_i;

        while (old_i < ndim_ && prod < target) {
            if (old_i > group_start) {
                // Merging consecutive dims: verify stride consistency
                if (_meta.strides[old_i - 1] != _meta.strides[old_i] * static_cast<ptrdiff_t>(_meta.shape[old_i])) {
                    EXCEPTION_SHAPE_MISMATCH;
                }
            }
            prod *= _meta.shape[old_i];
            old_i++;
        }

        if (prod != target) {
            EXCEPTION_SHAPE_MISMATCH;
        }

        // Stride for new dim = stride of innermost old dim in the merged group
        new_strides[new_i] = _meta.strides[old_i - 1];
    }

    if (old_i != ndim_) {
        EXCEPTION_SHAPE_MISMATCH;
    }

    TensorMeta new_meta;
    new_meta.dtype = _meta.dtype;
    new_meta.shape = shape;
    new_meta.strides = new_strides;
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

    TensorMeta new_meta;
    new_meta.dtype = _meta.dtype;
    new_meta.shape = shape;
    new_meta.strides = new_strides;
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    size_t ndim_ = ndim();
    CHECK_ARGUMENT(dim < ndim_, "slice: dim out of range.");
    CHECK_ARGUMENT(start <= end && end <= _meta.shape[dim], "slice: start/end out of range.");
    TensorMeta new_meta = _meta;
    new_meta.shape[dim] = end - start;
    size_t new_offset = _offset + start * static_cast<size_t>(_meta.strides[dim]) * elementSize();
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, new_offset));
}

void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());
    // Memcpy from host to device (or H2H if on CPU)
    llaisysMemcpyKind_t kind = (this->deviceType() == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D;
    core::context().runtime().api()->memcpy_sync(
        this->data(),
        src_,
        this->numel() * this->elementSize(),
        kind);
}

tensor_t Tensor::contiguous() const {
    if (this->isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }
    // Create a new contiguous tensor and copy data
    auto new_tensor = Tensor::create(_meta.shape, _meta.dtype, this->deviceType(), this->deviceId());
    // Copy element by element for non-contiguous layout
    size_t ndim_ = ndim();
    size_t numel_ = numel();
    size_t elem_size = elementSize();
    std::vector<size_t> src_idx(ndim_, 0);

    // For simple case: copy via memcpy if possible
    // Since we don't have a generic element-wise copy, allocate a temp buffer
    // Actually, for common cases we can just use D2D memcpy if on same device
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        // Copy row by row for CPU
        size_t rows = 1;
        for (size_t i = 0; i + 1 < ndim_; i++) {
            rows *= _meta.shape[i];
        }
        size_t row_size = _meta.shape[ndim_ - 1] * elem_size;
        ptrdiff_t src_row_stride = _meta.strides[ndim_ - 2] * static_cast<ptrdiff_t>(elem_size);
        ptrdiff_t dst_row_stride = static_cast<ptrdiff_t>(row_size);

        auto *src = this->data();
        auto *dst = new_tensor->data();
        for (size_t r = 0; r < rows; r++) {
            std::memcpy(dst, src, row_size);
            src += src_row_stride;
            dst += dst_row_stride;
        }
        return new_tensor;
    }

    // For device tensors: use runtime memcpy row by row
    // For now, just create new contiguous and use the runtime to copy
    core::context().setDevice(this->deviceType(), this->deviceId());
    auto api = core::context().runtime().api();
    if (ndim_ <= 2) {
        size_t rows = (ndim_ == 1) ? 1 : _meta.shape[0];
        size_t row_size = _meta.shape[ndim_ - 1] * elem_size;
        ptrdiff_t src_stride = (ndim_ == 1) ? static_cast<ptrdiff_t>(row_size) : _meta.strides[0] * static_cast<ptrdiff_t>(elem_size);

        auto *src_ptr = this->data();
        auto *dst_ptr = new_tensor->data();
        for (size_t r = 0; r < rows; r++) {
            api->memcpy_sync(dst_ptr, src_ptr, row_size, LLAISYS_MEMCPY_D2D);
            src_ptr += src_stride;
            dst_ptr += row_size;
        }
        return new_tensor;
    }

    // Fallback: allocate host buffer, copy from device to host, then back
    // This handles arbitrary non-contiguous layouts
    size_t total_bytes = numel_ * elem_size;
    auto host_buf = std::make_unique<std::byte[]>(total_bytes);
    // Copy contiguous destination to host first (as template), then read back
    // Actually this approach only works for simple cases.
    // For now, throw if we can't handle it
    EXCEPTION_SHAPE_MISMATCH; // TODO: implement general contiguous conversion
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    // Reshape tries view first; if not possible, returns contiguous copy
    try {
        return this->view(shape);
    } catch (const std::exception &) {
        // view failed, try to make contiguous first then view
        return this->contiguous()->view(shape);
    }
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    if (device_type == this->deviceType() && (device < 0 || device == this->deviceId())) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }
    // Create a new tensor on the target device
    size_t numel_ = numel();
    size_t elem_size = elementSize();
    auto new_tensor = Tensor::create(_meta.shape, _meta.dtype, device_type, device >= 0 ? device : 0);

    core::context().setDevice(this->deviceType(), this->deviceId());
    auto src_api = core::context().runtime().api();
    core::context().setDevice(device_type, device >= 0 ? device : 0);
    auto dst_api = core::context().runtime().api();

    size_t total_bytes = numel_ * elem_size;

    if (this->isContiguous()) {
        // Direct copy via host: device → host → target device
        // Get source data to host
        core::context().setDevice(this->deviceType(), this->deviceId());
        // For contiguous tensors, we can copy the whole block
        auto host_buf = std::make_unique<std::byte[]>(total_bytes);
        // Copy from src device to host
        src_api->memcpy_sync(host_buf.get(), this->data(), total_bytes,
            (this->deviceType() == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2H);
        // Copy from host to dst device
        core::context().setDevice(device_type, device >= 0 ? device : 0);
        dst_api->memcpy_sync(new_tensor->data(), host_buf.get(), total_bytes,
            (device_type == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D);
    } else {
        // For non-contiguous: make contiguous first, then transfer
        return this->contiguous()->to(device_type, device);
    }
    return new_tensor;
}

} // namespace llaisys
