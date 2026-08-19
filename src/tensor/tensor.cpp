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

// 为将 `old_shape`/`old_strides` 重塑为 `new_shape`（不拷贝数据）的视图计算步长。
// 若视图与现有内存布局不兼容则返回 false（参照 PyTorch 的 view 规则）。
static bool computeViewStrides(
    const std::vector<size_t> &old_shape,
    const std::vector<ptrdiff_t> &old_strides,
    const std::vector<size_t> &new_shape,
    std::vector<ptrdiff_t> &out_strides) {
    out_strides.assign(new_shape.size(), 1);

    // numel == 0：零元素张量可被视图为任何具有相同（零）numel 的形状。
    // 参照 PyTorch 的 computeStride_impl：若形状相同则保留原步长；
    // 否则合成 resize 风格的步长（最右为 1，其余 = max(next_size, 1) *
    // next_stride）。否则下面的 run 合并循环会看到 old_size 坍缩为 0，
    // 从而错误地拒绝该视图。
    size_t old_numel = std::accumulate(old_shape.begin(), old_shape.end(),
                                       size_t(1), std::multiplies<size_t>());
    if (old_numel == 0) {
        if (old_shape == new_shape) {
            out_strides = old_strides;
            return true;
        }
        out_strides.assign(new_shape.size(), 1);
        for (int64_t i = (int64_t)new_shape.size() - 2; i >= 0; i--) {
            size_t next = new_shape[i + 1] ? new_shape[i + 1] : 1;
            out_strides[i] = (ptrdiff_t)next * out_strides[i + 1];
        }
        return true;
    }

    // 折叠源张量中 size-1 的维度：它们不占据长度，
    // 也不影响视图是否可行。
    std::vector<size_t> os;
    std::vector<ptrdiff_t> ost;
    for (size_t i = 0; i < old_shape.size(); i++) {
        if (old_shape[i] != 1) {
            os.push_back(old_shape[i]);
            ost.push_back(old_strides[i]);
        }
    }
    if (os.empty()) {
        for (auto s : new_shape) {
            if (s != 1) return false;
        }
        return true;
    }

    int64_t oi = (int64_t)os.size() - 1;          // 当前旧维度（run 的最内层）
    int64_t old_size = (int64_t)os[oi];           // 当前 run 的组合尺寸
    int64_t inner_stride = ost[oi];               // 当前 run 的最内层步长
    int64_t cur_stride = inner_stride;            // 分配给下一个新维度的步长
    int64_t extent = 1;                           // 当前 run 已消耗的扁平元素个数

    for (int64_t ni = (int64_t)new_shape.size() - 1; ni >= 0; ni--) {
        int64_t ns = (int64_t)new_shape[ni];
        if (ns == 1) {
            out_strides[ni] = cur_stride;
            continue;
        }
        out_strides[ni] = cur_stride;
        extent *= ns;

        // 当新维度跨越当前 run 之外时，合并连续的旧维度。
        while (extent > old_size) {
            if (oi - 1 < 0) return false;
            if (ost[oi - 1] != ost[oi] * (int64_t)os[oi]) return false;
            oi--;
            old_size *= (int64_t)os[oi];
        }

        if (extent == old_size) {
            // run 已完全消耗；在下一个旧维度上开始新的 run。
            oi--;
            if (oi >= 0) {
                old_size = (int64_t)os[oi];
                inner_stride = ost[oi];
                cur_stride = inner_stride;
            }
            extent = 1;
        } else {
            // extent < old_size：拆分当前 run。
            cur_stride = inner_stride * extent;
        }
    }

    // 若仍有未被消耗的旧维度，则说明 numel 不匹配。
    if (oi >= 0) return false;
    return true;
}

bool Tensor::isContiguous() const {
    size_t expected = 1;
    for (int64_t i = (int64_t)_meta.shape.size() - 1; i >= 0; i--) {
        if (_meta.shape[i] == 1) {
            continue;
        }
        if (_meta.strides[i] != (ptrdiff_t)expected) {
            return false;
        }
        expected *= _meta.shape[i];
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == this->ndim(), "permute order length must equal ndim");
    std::vector<bool> seen(this->ndim(), false);
    for (auto d : order) {
        CHECK_ARGUMENT(d < this->ndim(), "permute order has invalid dimension index");
        CHECK_ARGUMENT(!seen[d], "permute order must be a permutation");
        seen[d] = true;
    }

    std::vector<size_t> new_shape(this->ndim());
    std::vector<ptrdiff_t> new_strides(this->ndim());
    for (size_t i = 0; i < this->ndim(); i++) {
        new_shape[i] = _meta.shape[order[i]];
        new_strides[i] = _meta.strides[order[i]];
    }
    TensorMeta new_meta{_meta.dtype, new_shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    size_t new_numel = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    CHECK_ARGUMENT(new_numel == this->numel(), "view shape has wrong number of elements");

    std::vector<ptrdiff_t> new_strides;
    bool ok = computeViewStrides(_meta.shape, _meta.strides, shape, new_strides);
    ASSERT(ok, "view is not compatible with the tensor's strides, call contiguous() first");

    TensorMeta new_meta{_meta.dtype, shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < this->ndim(), "slice dimension out of range");
    CHECK_ARGUMENT(start <= end && end <= _meta.shape[dim], "slice range out of bounds");

    std::vector<size_t> new_shape = _meta.shape;
    new_shape[dim] = end - start;
    TensorMeta new_meta{_meta.dtype, new_shape, _meta.strides};
    size_t new_offset = _offset + start * _meta.strides[dim] * this->elementSize();
    return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, new_offset));
}

void Tensor::load(const void *src_) {
    core::context().setDevice(this->deviceType(), this->deviceId());
    llaisysMemcpyKind_t kind = (this->deviceType() == LLAISYS_DEVICE_CPU)
                                   ? LLAISYS_MEMCPY_H2H
                                   : LLAISYS_MEMCPY_H2D;
    core::context().runtime().api()->memcpy_sync(
        this->data(), src_, this->numel() * this->elementSize(), kind);
}

tensor_t Tensor::contiguous() const {
    if (this->isContiguous()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    auto out = Tensor::create(_meta.shape, _meta.dtype, this->deviceType(), this->deviceId());
    size_t dtype_size = this->elementSize();
    size_t n = this->numel();

    core::context().setDevice(this->deviceType(), this->deviceId());
    auto *api = core::context().runtime().api();
    llaisysMemcpyKind_t kind = (this->deviceType() == LLAISYS_DEVICE_CPU)
                                   ? LLAISYS_MEMCPY_H2H
                                   : LLAISYS_MEMCPY_D2D;

    const std::byte *src_base = this->data();
    std::byte *dst_base = out->data();
    std::vector<size_t> idx(this->ndim(), 0);
    for (size_t flat = 0; flat < n; flat++) {
        size_t src_off = 0;
        for (size_t d = 0; d < this->ndim(); d++) {
            src_off += idx[d] * _meta.strides[d];
        }
        api->memcpy_sync(dst_base + flat * dtype_size,
                         src_base + src_off * dtype_size,
                         dtype_size,
                         kind);
        for (int64_t d = (int64_t)this->ndim() - 1; d >= 0; d--) {
            if (++idx[d] < _meta.shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
    return out;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    size_t new_numel = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    CHECK_ARGUMENT(new_numel == this->numel(), "reshape shape has wrong number of elements");

    std::vector<ptrdiff_t> new_strides;
    if (computeViewStrides(_meta.shape, _meta.strides, shape, new_strides)) {
        TensorMeta new_meta{_meta.dtype, shape, new_strides};
        return std::shared_ptr<Tensor>(new Tensor(new_meta, _storage, _offset));
    }

    // 回退为先做连续拷贝，再进行视图。
    auto contig = this->contiguous();
    bool ok = computeViewStrides(contig->_meta.shape, contig->_meta.strides, shape, new_strides);
    ASSERT(ok, "reshape failed even after contiguous()");
    TensorMeta new_meta{_meta.dtype, shape, new_strides};
    return std::shared_ptr<Tensor>(new Tensor(new_meta, contig->_storage, contig->_offset));
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    int target_device = (device < 0) ? 0 : device;

    if (device_type == this->deviceType() && target_device == this->deviceId()) {
        return std::shared_ptr<Tensor>(new Tensor(_meta, _storage, _offset));
    }

    // 设备到（不同）设备的传输经由主机内存中转。
    if (device_type != LLAISYS_DEVICE_CPU && this->deviceType() != LLAISYS_DEVICE_CPU) {
        auto host = this->to(LLAISYS_DEVICE_CPU, 0);
        return host->to(device_type, target_device);
    }

    auto src = this->contiguous();
    auto out = Tensor::create(src->_meta.shape, src->_meta.dtype, device_type, target_device);

    core::context().setDevice(src->deviceType(), src->deviceId());
    llaisysMemcpyKind_t kind;
    if (src->deviceType() == LLAISYS_DEVICE_CPU) {
        kind = (device_type == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D;
    } else {
        kind = (device_type == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_D2H : LLAISYS_MEMCPY_D2D;
    }
    core::context().runtime().api()->memcpy_sync(
        out->data(), src->data(), src->numel() * src->elementSize(), kind);
    return out;
}

} // namespace llaisys
