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
    if(this->numel() == 0) {
        return true;
    }

    ptrdiff_t expected_stride = 1;
    for(size_t i = this->ndim(); i-- > 0;) {
        if(this->shape()[i] == 1) {
            continue;
        }

        if(this->strides()[i] != expected_stride) {
            return false;
        }

        expected_stride *= static_cast<ptrdiff_t>(this->shape()[i]);
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(
        order.size() == this->ndim(),
        "Permute order must have the same size as tensor ndim."
    );

    TensorMeta new_meta;
    new_meta.dtype = this->dtype();
    new_meta.shape.resize(this->ndim());
    new_meta.strides.resize(this->ndim());

    std::vector<bool> seen(this->ndim(), false);

    //逐元素检查order是否溢出，是否重复，必须合法
    //根据order将原shape和strides传入新的meta
    for(size_t i = 0; i < this->ndim(); ++i) {
        const size_t source_dim = order[i];

        CHECK_ARGUMENT(
            source_dim < this->ndim(),
            "Permute dimension is out of range."
        );

        CHECK_ARGUMENT(
            !seen[source_dim],
            "Permute order contains duplicate dimensions."
        );

        seen[source_dim] = true;
        new_meta.shape[i] = this->shape()[source_dim];
        new_meta.strides[i] = this->strides()[source_dim];
    }

    return std::shared_ptr<Tensor>(
        new Tensor(std::move(new_meta), _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    const size_t new_numel = std::accumulate(
        shape.begin(),
        shape.end(),
        size_t{1},
        std::multiplies<size_t>()
    );

    CHECK_ARGUMENT(
        new_numel == this->numel(),
        "View shape must preserve the number of elements."
    );

    std::vector<ptrdiff_t> new_strides(shape.size());

    if(this->numel() == 0 || this->ndim()==0) {
        ptrdiff_t stride = 1;

        for(size_t i = shape.size(); i-- > 0;) {
            new_strides[i] = stride;
            stride *= static_cast<ptrdiff_t>(shape[i]);
        }

        TensorMeta new_meta{
            this->dtype(),
            shape,
            std::move(new_strides)
        };

        return std::shared_ptr<Tensor>(new Tensor(std::move(new_meta), _storage, _offset));
    }

    for(const ptrdiff_t stride : this->strides()) {
        CHECK_ARGUMENT(
            stride >= 0,
            "Negative strides are not supported."
        );
    }

    ptrdiff_t view_dim = static_cast<ptrdiff_t>(shape.size()) - 1;

    size_t tensor_numel = 1;
    size_t view_numel = 1;

    ptrdiff_t chunk_base_stride = this->strides().back();

    for(size_t tensor_dim = this->ndim(); tensor_dim-- > 0;) {
        tensor_numel *= this->shape()[tensor_dim];

        const bool chunk_boundary =
            tensor_dim == 0
            || (this->shape()[tensor_dim - 1] != 1
                && this->strides()[tensor_dim - 1]
                    != static_cast<ptrdiff_t>(tensor_numel)
                        * chunk_base_stride
        );

        if(!chunk_boundary) {
            continue;
        }

        while (view_dim >= 0
               && (view_numel < tensor_numel
                    || shape[static_cast<size_t>(view_dim)] ==1)
        ) {
            const size_t current_view_dim = static_cast<size_t>(view_dim);

            new_strides[current_view_dim] =
                static_cast<ptrdiff_t>(view_numel)
                * chunk_base_stride;

            view_numel *= shape[current_view_dim];
            --view_dim;
        }

        CHECK_ARGUMENT(
            view_numel == tensor_numel,
            "View shape is incompatible with tensor strides."
        );

        if(tensor_dim > 0) {
            chunk_base_stride =
                this->strides()[tensor_dim - 1];

            tensor_numel = 1;
            view_numel = 1;
        }
    }

    CHECK_ARGUMENT(
        view_dim == -1,
        "View shape is incompatible with tensor strides."
    );

    TensorMeta new_meta{
        this->dtype(),
        shape,
        std::move(new_strides)
    };

    return std::shared_ptr<Tensor>(new Tensor(std::move(new_meta), _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(
        dim < this->ndim(),
        "Slice dimension is out of range."
    );

    CHECK_ARGUMENT(
        start <= end,
        "Slice start must not be greater than end."
    );

    CHECK_ARGUMENT(
        end <= this->shape()[dim],
        "Slice end is out of range."
    );

    CHECK_ARGUMENT(
        this->strides()[dim] >= 0,
        "Negative strides are not supported."
    );

    TensorMeta new_meta = _meta;
    new_meta.shape[dim] = end - start;

    const size_t offset_delta =
        start
        *static_cast<size_t>(this->strides()[dim])
        *this->elementSize();

    const size_t new_offset = _offset + offset_delta;

    return std::shared_ptr<Tensor>(new Tensor(std::move(new_meta), _storage, new_offset));
}

void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());

    const auto kind = this->deviceType() == LLAISYS_DEVICE_CPU
                            ? LLAISYS_MEMCPY_H2H
                            : LLAISYS_MEMCPY_H2D;

    core::context().runtime().api()->memcpy_sync(
        this->data(),
        src_,
        this->numel() * this->elementSize(),
        kind
    );
}

tensor_t Tensor::contiguous() const {
    for(const ptrdiff_t stride : this->strides()) {
        CHECK_ARGUMENT(
            stride >= 0,
            "Negative strides are not supported."
        );
    }

    if(this->isContiguous()) {
        return std::shared_ptr<Tensor>(
            new Tensor(_meta, _storage, _offset));
    }

    tensor_t result = Tensor::create(
        this->shape(),
        this->dtype(),
        this->deviceType(),
        this->deviceId()
    );

    core::context().setDevice(
        this->deviceType(),
        this->deviceId()
    );

    const auto copy_kind =
        this->deviceType() == LLAISYS_DEVICE_CPU
            ? LLAISYS_MEMCPY_H2H
            : LLAISYS_MEMCPY_D2D;

    const size_t element_size = this->elementSize();

    for(size_t linear_index = 0;
        linear_index < this->numel();
        ++linear_index
    ) {
        size_t remaining = linear_index;
        size_t source_element_offset = 0;

        for(size_t dim = this->ndim(); dim-- > 0;) {
            const size_t coordinate =  remaining % this->shape()[dim];
            remaining /= this->shape()[dim];

            source_element_offset +=
                coordinate * static_cast<size_t>(this->strides()[dim]);
        }

        core::context().runtime().api()->memcpy_sync(
            result->data() + linear_index * element_size,
            this->data() + source_element_offset * element_size,
            element_size,
            copy_kind
        );
    }

    return result;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    const size_t new_numel = std::accumulate(
        shape.begin(),
        shape.end(),
        size_t{1},
        std::multiplies<size_t>()
    );

    CHECK_ARGUMENT(
        new_numel == this->numel(),
        "Reshape must preserve the number of elements."
    );

    try{
        return this->view(shape);
    } catch(const std::invalid_argument &) {
        return this->contiguous()->view(shape);
    }
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    CHECK_ARGUMENT(
        static_cast<int>(device_type) >= 0
            && device_type < LLAISYS_DEVICE_TYPE_COUNT,
        "Target device type is invalid."
    );

    int target_device = device;

    if(target_device < 0) {
        target_device =
            device_type == this->deviceType()
                ? this->deviceId()
                : 0;
    }

    CHECK_ARGUMENT(
        target_device >= 0,
        "Target device id must be non-negative."
    );

    CHECK_ARGUMENT(
        device_type != LLAISYS_DEVICE_CPU
            || target_device == 0,
        "CPU device id must be 0."
    );

    tensor_t source = this->contiguous();

    tensor_t result = Tensor::create(
        source->shape(),
        source->dtype(),
        device_type,
        target_device
    );

    const bool source_is_host =
        source->deviceType() == LLAISYS_DEVICE_CPU;

    const bool target_is_host =
        result->deviceType() == LLAISYS_DEVICE_CPU;

    llaisysMemcpyKind_t copy_kind;

    if (source_is_host && target_is_host) {
        copy_kind = LLAISYS_MEMCPY_H2H;
    } else if (source_is_host && !target_is_host) {
        copy_kind = LLAISYS_MEMCPY_H2D;
    } else if (!source_is_host && target_is_host) {
        copy_kind = LLAISYS_MEMCPY_D2H;
    } else {
        copy_kind = LLAISYS_MEMCPY_D2D;
    }

    if(copy_kind == LLAISYS_MEMCPY_D2H) {
        core::context().setDevice(
            source->deviceType(),
            source->deviceId()
        );
    } else {
        core::context().setDevice(
            result->deviceType(),
            result->deviceId()
        );
    }

    const size_t size_bytes  = source->numel() * source->elementSize();

    if(size_bytes > 0) {
        core::context().runtime().api()->memcpy_sync(
            result->data(),
            source->data(),
            size_bytes,
            copy_kind
        );
    }

    return result;
}

} // namespace llaisys
