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
    ptrdiff_t expected = 1;
    for (size_t i = _meta.shape.size(); i-- > 0;) {
        if (_meta.shape[i] == 1) {
            continue;
        }
        if (_meta.strides[i] != expected) {
            return false;
        }
        expected *= static_cast<ptrdiff_t>(_meta.shape[i]);
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    const size_t ndim_ = ndim();
    CHECK_ARGUMENT(order.size() == ndim_, "permute: order size must equal tensor ndim");
    std::vector<bool> seen(ndim_, false);

    TensorMeta meta{_meta.dtype, {}, {}};
    meta.shape.reserve(ndim_);
    meta.strides.reserve(ndim_);
    for (auto o : order) {
        CHECK_ARGUMENT(o < ndim_ && !seen[o], "permute: order must be a permutation of [0, ndim)");
        seen[o] = true;
        meta.shape.push_back(_meta.shape[o]);
        meta.strides.push_back(_meta.strides[o]);
    }
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    size_t new_numel = 1;
    for (auto s : shape) {
        new_numel *= s;
    }
    CHECK_ARGUMENT(new_numel == numel(), "view: new shape must have the same number of elements");

    std::vector<ptrdiff_t> new_strides(shape.size(), 1);

    if (isContiguous()) {
        // Packed layout: recompute strides directly.
        ptrdiff_t stride = 1;
        for (size_t i = shape.size(); i-- > 0;) {
            new_strides[i] = stride;
            stride *= static_cast<ptrdiff_t>(shape[i]);
        }
    } else {
        // General case: match every new dimension against consecutive old
        // dimensions. Old dims of size 1 carry no layout information.
        std::vector<size_t> old_shape;
        std::vector<ptrdiff_t> old_strides;
        for (size_t i = 0; i < ndim(); i++) {
            if (_meta.shape[i] != 1) {
                old_shape.push_back(_meta.shape[i]);
                old_strides.push_back(_meta.strides[i]);
            }
        }

        size_t oi = 0; // index into old_shape/old_strides
        for (size_t ni = 0; ni < shape.size(); ni++) {
            if (shape[ni] == 1) {
                new_strides[ni] = 1; // stride of a size-1 dim is irrelevant
                continue;
            }
            size_t remaining = shape[ni];
            ptrdiff_t group_stride = 0;
            size_t prev = 0;
            bool first = true;
            while (remaining > 1) {
                CHECK_ARGUMENT(oi < old_shape.size(), "view: shape is incompatible with tensor strides");
                const size_t s = old_shape[oi];
                CHECK_ARGUMENT(remaining % s == 0, "view: shape is incompatible with tensor strides");
                if (first) {
                    group_stride = old_strides[oi];
                    first = false;
                } else {
                    // Merging dims is only possible when they are adjacent in
                    // memory: stride[prev] == stride[cur] * shape[cur].
                    CHECK_ARGUMENT(old_strides[prev] == old_strides[oi] * static_cast<ptrdiff_t>(s),
                                   "view: cannot merge non-adjacent dimensions without copying data");
                }
                remaining /= s;
                prev = oi;
                oi++;
            }
            new_strides[ni] = group_stride;
        }
    }

    TensorMeta meta{_meta.dtype, shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < ndim(), "slice: dim out of range");
    CHECK_ARGUMENT(start <= end && end <= _meta.shape[dim], "slice: invalid [start, end) range");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;
    // Strides are in elements while _offset is in bytes.
    const size_t offset = _offset + start * static_cast<size_t>(_meta.strides[dim]) * elementSize();
    return std::shared_ptr<Tensor>(new Tensor(meta, _storage, offset));
}

void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());
    auto api = core::context().runtime().api();
    const llaisysMemcpyKind_t kind =
        this->deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D;
    const size_t esize = elementSize();

    if (isContiguous()) {
        api->memcpy_sync(this->data(), src_, numel() * esize, kind);
        return;
    }

    // Non-contiguous tensor: the host source is packed row-major, so copy
    // element by element following this tensor's strides.
    const std::byte *src = static_cast<const std::byte *>(src_);
    std::vector<size_t> idx(ndim(), 0);
    for (size_t flat = 0; flat < numel(); flat++) {
        ptrdiff_t off = 0;
        for (size_t d = 0; d < ndim(); d++) {
            off += static_cast<ptrdiff_t>(idx[d]) * _meta.strides[d];
        }
        api->memcpy_sync(this->data() + off * static_cast<ptrdiff_t>(esize),
                         src + flat * esize, esize, kind);
        for (size_t d = ndim(); d-- > 0;) {
            if (++idx[d] < _meta.shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}

tensor_t Tensor::contiguous() const {
    if (isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    auto out = Tensor::create(_meta.shape, _meta.dtype, deviceType(), deviceId());
    core::context().setDevice(deviceType(), deviceId());
    auto api = core::context().runtime().api();
    const llaisysMemcpyKind_t kind =
        deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2D;
    const size_t esize = elementSize();

    std::vector<size_t> idx(ndim(), 0);
    for (size_t flat = 0; flat < numel(); flat++) {
        ptrdiff_t off = 0;
        for (size_t d = 0; d < ndim(); d++) {
            off += static_cast<ptrdiff_t>(idx[d]) * _meta.strides[d];
        }
        api->memcpy_sync(out->data() + flat * esize,
                         this->data() + off * static_cast<ptrdiff_t>(esize),
                         esize, kind);
        for (size_t d = ndim(); d-- > 0;) {
            if (++idx[d] < _meta.shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
    return out;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
        try {
        return this->view(shape);
    } catch (const std::invalid_argument &) {
        
        return this->contiguous()->view(shape);
    }
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    if (device == -1) {
        device = (device_type == deviceType()) ? deviceId() : 0;
    }
    if (device_type == deviceType() && device == deviceId()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    auto out = Tensor::create(_meta.shape, _meta.dtype, device_type, device);
  
    auto src = this->contiguous();

    const bool src_host = deviceType() == LLAISYS_DEVICE_CPU;
    const bool dst_host = device_type == LLAISYS_DEVICE_CPU;
    llaisysMemcpyKind_t kind;
    if (src_host && dst_host) {
        kind = LLAISYS_MEMCPY_H2H;
    } else if (src_host) {
        kind = LLAISYS_MEMCPY_H2D;
    } else if (dst_host) {
        kind = LLAISYS_MEMCPY_D2H;
    } else {
        kind = LLAISYS_MEMCPY_D2D;
    }


    if (!dst_host) {
        core::context().setDevice(device_type, device);
    } else {
        core::context().setDevice(deviceType(), deviceId());
    }
    core::context().runtime().api()->memcpy_sync(
        out->data(), src->data(), numel() * elementSize(), kind);
    return out;
}

} // namespace llaisys
