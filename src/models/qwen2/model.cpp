#include "model.hpp"

#include "../../llaisys/llaisys_tensor.hpp"
#include "../../utils.hpp"
#include "../../core/context/context.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

#include <vector>
#include <algorithm>
#include <cmath>

namespace llaisys::models {

Qwen2Model::Qwen2Model(
    const LlaisysQwen2Meta &meta,
    llaisysDeviceType_t device,
    int device_id)
    : _meta(meta),
      _device(device),
      _device_id(device_id) {

    // 检查模型结构参数，避免创建形状错误的权重。
    CHECK_ARGUMENT(_meta.nlayer > 0, "number of layers must be positive");
    CHECK_ARGUMENT(_meta.hs > 0, "hidden size must be positive");
    CHECK_ARGUMENT(_meta.nh > 0, "number of heads must be positive");
    CHECK_ARGUMENT(_meta.nkvh > 0, "number of KV heads must be positive");
    CHECK_ARGUMENT(_meta.dh > 0, "head dimension must be positive");
    CHECK_ARGUMENT(_meta.di > 0, "intermediate size must be positive");
    CHECK_ARGUMENT(_meta.voc > 0, "vocabulary size must be positive");
    CHECK_ARGUMENT(_meta.maxseq > 0, "maximum sequence length must be positive");
    CHECK_ARGUMENT(
        _meta.nh % _meta.nkvh == 0,
        "number of attention heads must be divisible by KV heads");
    CHECK_ARGUMENT(
        _meta.hs == _meta.nh * _meta.dh,
        "hidden size must equal number of heads times head dimension");

    const std::size_t q_out = _meta.nh * _meta.dh;
    const std::size_t kv_out = _meta.nkvh * _meta.dh;

    // 3 个全局权重，加上每层 12 个权重。
    _owned_weights.reserve(3 + _meta.nlayer * 12);

    // 分配词嵌入、输出投影和最终 RMSNorm 权重。
    _weights.in_embed = createWeight({_meta.voc, _meta.hs});
    _weights.out_embed = createWeight({_meta.voc, _meta.hs});
    _weights.out_norm_w = createWeight({_meta.hs});

    // 为每层权重句柄数组预留空间。
    _attn_norm_w.resize(_meta.nlayer);
    _attn_q_w.resize(_meta.nlayer);
    _attn_q_b.resize(_meta.nlayer);
    _attn_k_w.resize(_meta.nlayer);
    _attn_k_b.resize(_meta.nlayer);
    _attn_v_w.resize(_meta.nlayer);
    _attn_v_b.resize(_meta.nlayer);
    _attn_o_w.resize(_meta.nlayer);

    _mlp_norm_w.resize(_meta.nlayer);
    _mlp_gate_w.resize(_meta.nlayer);
    _mlp_up_w.resize(_meta.nlayer);
    _mlp_down_w.resize(_meta.nlayer);

    // 将数组地址提供给公开的 C 权重结构。
    _weights.attn_norm_w = _attn_norm_w.data();
    _weights.attn_q_w = _attn_q_w.data();
    _weights.attn_q_b = _attn_q_b.data();
    _weights.attn_k_w = _attn_k_w.data();
    _weights.attn_k_b = _attn_k_b.data();
    _weights.attn_v_w = _attn_v_w.data();
    _weights.attn_v_b = _attn_v_b.data();
    _weights.attn_o_w = _attn_o_w.data();

    _weights.mlp_norm_w = _mlp_norm_w.data();
    _weights.mlp_gate_w = _mlp_gate_w.data();
    _weights.mlp_up_w = _mlp_up_w.data();
    _weights.mlp_down_w = _mlp_down_w.data();

    // 按照 safetensors 中的真实形状创建每一层权重。
    for (std::size_t layer = 0; layer < _meta.nlayer; ++layer) {
        _attn_norm_w[layer] = createWeight({_meta.hs});

        _attn_q_w[layer] = createWeight({q_out, _meta.hs});
        _attn_q_b[layer] = createWeight({q_out});

        _attn_k_w[layer] = createWeight({kv_out, _meta.hs});
        _attn_k_b[layer] = createWeight({kv_out});

        _attn_v_w[layer] = createWeight({kv_out, _meta.hs});
        _attn_v_b[layer] = createWeight({kv_out});

        _attn_o_w[layer] = createWeight({_meta.hs, q_out});

        _mlp_norm_w[layer] = createWeight({_meta.hs});
        _mlp_gate_w[layer] = createWeight({_meta.di, _meta.hs});
        _mlp_up_w[layer] = createWeight({_meta.di, _meta.hs});
        _mlp_down_w[layer] = createWeight({_meta.hs, _meta.di});
    }

    // 缓存张量将在第一次推理时按实际长度分配。
    _key_cache.resize(_meta.nlayer);
    _value_cache.resize(_meta.nlayer);
}

Qwen2Model::~Qwen2Model() = default;

llaisysTensor_t Qwen2Model::createWeight(
    std::initializer_list<std::size_t> shape) {

    auto handle = std::make_unique<LlaisysTensor>();

    handle->tensor = Tensor::create(
        std::vector<std::size_t>(shape),
        _meta.dtype,
        _device,
        _device_id);

    llaisysTensor_t raw_handle = handle.get();
    _owned_weights.emplace_back(std::move(handle));

    return raw_handle;
}

tensor_t Qwen2Model::createTensor(
    const std::vector<std::size_t> &shape,
    llaisysDataType_t dtype) const {

    // 确保张量在模型所在设备上创建。
    core::context().setDevice(
        _device,
        _device_id);

    return Tensor::create(
        shape,
        dtype,
        _device,
        _device_id);
}

void Qwen2Model::copyTensorData(
    tensor_t destination,
    tensor_t source) const {

    CHECK_ARGUMENT(
        destination != nullptr,
        "copy destination must not be null");
    CHECK_ARGUMENT(
        source != nullptr,
        "copy source must not be null");

    CHECK_ARGUMENT(
        destination->shape() == source->shape(),
        "copy tensor shapes must match");
    CHECK_ARGUMENT(
        destination->dtype() == source->dtype(),
        "copy tensor data types must match");
    CHECK_ARGUMENT(
        destination->deviceType() == source->deviceType()
            && destination->deviceId() == source->deviceId(),
        "copy tensors must be on the same device");
    CHECK_ARGUMENT(
        destination->isContiguous()
            && source->isContiguous(),
        "copy tensors must be contiguous");

    const std::size_t bytes =
        source->numel() * source->elementSize();

    if (bytes == 0) {
        return;
    }

    core::context().setDevice(
        destination->deviceType(),
        destination->deviceId());

    core::context().runtime().api()->memcpy_sync(
        destination->data(),
        source->data(),
        bytes,
        LLAISYS_MEMCPY_D2D);
}

void Qwen2Model::ensureCacheCapacity(
    std::size_t required) {

    CHECK_ARGUMENT(
        required > 0,
        "required cache capacity must be positive");
    CHECK_ARGUMENT(
        required <= _meta.maxseq,
        "required cache capacity exceeds model limit");

    if (required <= _cache_capacity) {
        return;
    }

    // 第一次至少分配128个位置，后续按两倍扩容。
    std::size_t new_capacity =
        _cache_capacity == 0
            ? std::min<std::size_t>(
                  128,
                  _meta.maxseq)
            : _cache_capacity;

    while (new_capacity < required) {
        if (new_capacity > _meta.maxseq / 2) {
            new_capacity = _meta.maxseq;
        } else {
            new_capacity *= 2;
        }
    }

    for (
        std::size_t layer = 0;
        layer < _meta.nlayer;
        ++layer) {

        auto new_key_cache = createTensor(
            {
                new_capacity,
                _meta.nkvh,
                _meta.dh,
            },
            _meta.dtype);

        auto new_value_cache = createTensor(
            {
                new_capacity,
                _meta.nkvh,
                _meta.dh,
            },
            _meta.dtype);

        // 扩容时保留已有的有效缓存。
        if (_cache_length > 0) {
            CHECK_ARGUMENT(
                _key_cache[layer] != nullptr
                    && _value_cache[layer] != nullptr,
                "existing KV cache must not be null");

            auto old_key_prefix =
                _key_cache[layer]->slice(
                    0,
                    0,
                    _cache_length);

            auto old_value_prefix =
                _value_cache[layer]->slice(
                    0,
                    0,
                    _cache_length);

            auto new_key_prefix =
                new_key_cache->slice(
                    0,
                    0,
                    _cache_length);

            auto new_value_prefix =
                new_value_cache->slice(
                    0,
                    0,
                    _cache_length);

            copyTensorData(
                new_key_prefix,
                old_key_prefix);

            copyTensorData(
                new_value_prefix,
                old_value_prefix);
        }

        _key_cache[layer] =
            std::move(new_key_cache);

        _value_cache[layer] =
            std::move(new_value_cache);
    }

    _cache_capacity = new_capacity;
}

void Qwen2Model::resetCache() noexcept {
    // 保留已分配内存，下一段对话可以重复使用。
    _cache_length = 0;
    _token_history.clear();
    _last_prediction = -1;
}

std::int64_t Qwen2Model::forward(
    const std::int64_t *token_ids,
    std::size_t start_position,
    std::size_t token_count) {

    CHECK_ARGUMENT(
        token_ids != nullptr,
        "forward token IDs must not be null");
    CHECK_ARGUMENT(
        token_count > 0,
        "forward token count must be positive");
    CHECK_ARGUMENT(
        start_position <= _meta.maxseq
            && token_count
                   <= _meta.maxseq - start_position,
        "forward sequence exceeds model limit");

    const std::size_t total_length =
        start_position + token_count;

    CHECK_ARGUMENT(
        total_length <= _cache_capacity,
        "KV cache capacity is insufficient");

    // 将本批 Token 和它们的绝对位置传入模型。
    auto input_ids = createTensor(
        {token_count},
        LLAISYS_DTYPE_I64);

    input_ids->load(token_ids);

    std::vector<std::int64_t> positions(
        token_count);

    for (
        std::size_t index = 0;
        index < token_count;
        ++index) {

        positions[index] =
            static_cast<std::int64_t>(
                start_position + index);
    }

    auto position_ids = createTensor(
        {token_count},
        LLAISYS_DTYPE_I64);

    position_ids->load(positions.data());

    // Embedding: [token_count] -> [token_count, hs]
    auto hidden_states = createTensor(
        {token_count, _meta.hs},
        _meta.dtype);

    ops::embedding(
        hidden_states,
        input_ids,
        _weights.in_embed->tensor);

    const float attention_scale =
        1.0f
        / std::sqrt(
            static_cast<float>(_meta.dh));

    for (
        std::size_t layer = 0;
        layer < _meta.nlayer;
        ++layer) {

        // ========= Self Attention =========

        auto attention_residual = hidden_states;

        auto attention_norm = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        ops::rms_norm(
            attention_norm,
            hidden_states,
            _weights.attn_norm_w[layer]->tensor,
            _meta.epsilon);

        const std::size_t query_width =
            _meta.nh * _meta.dh;

        const std::size_t kv_width =
            _meta.nkvh * _meta.dh;

        auto query_2d = createTensor(
            {token_count, query_width},
            _meta.dtype);

        auto key_2d = createTensor(
            {token_count, kv_width},
            _meta.dtype);

        auto value_2d = createTensor(
            {token_count, kv_width},
            _meta.dtype);

        ops::linear(
            query_2d,
            attention_norm,
            _weights.attn_q_w[layer]->tensor,
            _weights.attn_q_b[layer]->tensor);

        ops::linear(
            key_2d,
            attention_norm,
            _weights.attn_k_w[layer]->tensor,
            _weights.attn_k_b[layer]->tensor);

        ops::linear(
            value_2d,
            attention_norm,
            _weights.attn_v_w[layer]->tensor,
            _weights.attn_v_b[layer]->tensor);

        auto query = query_2d->view(
            {
                token_count,
                _meta.nh,
                _meta.dh,
            });

        auto key = key_2d->view(
            {
                token_count,
                _meta.nkvh,
                _meta.dh,
            });

        auto value = value_2d->view(
            {
                token_count,
                _meta.nkvh,
                _meta.dh,
            });

        auto rotated_query = createTensor(
            {
                token_count,
                _meta.nh,
                _meta.dh,
            },
            _meta.dtype);

        auto rotated_key = createTensor(
            {
                token_count,
                _meta.nkvh,
                _meta.dh,
            },
            _meta.dtype);

        ops::rope(
            rotated_query,
            query,
            position_ids,
            _meta.theta);

        ops::rope(
            rotated_key,
            key,
            position_ids,
            _meta.theta);

        CHECK_ARGUMENT(
            _key_cache[layer] != nullptr
                && _value_cache[layer] != nullptr,
            "KV cache has not been allocated");

        // 把当前批次的 K/V 写入缓存的对应区间。
        auto key_destination =
            _key_cache[layer]->slice(
                0,
                start_position,
                total_length);

        auto value_destination =
            _value_cache[layer]->slice(
                0,
                start_position,
                total_length);

        copyTensorData(
            key_destination,
            rotated_key);

        copyTensorData(
            value_destination,
            value);

        // Attention 使用从位置0开始的全部有效缓存。
        auto cached_keys =
            _key_cache[layer]->slice(
                0,
                0,
                total_length);

        auto cached_values =
            _value_cache[layer]->slice(
                0,
                0,
                total_length);

        auto attention_value = createTensor(
            {
                token_count,
                _meta.nh,
                _meta.dh,
            },
            _meta.dtype);

        ops::self_attention(
            attention_value,
            rotated_query,
            cached_keys,
            cached_values,
            attention_scale);

        auto attention_2d =
            attention_value->view(
                {token_count, _meta.hs});

        auto attention_output = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        // Qwen2 的 o_proj 没有 bias。
        ops::linear(
            attention_output,
            attention_2d,
            _weights.attn_o_w[layer]->tensor,
            nullptr);

        auto post_attention = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        ops::add(
            post_attention,
            attention_residual,
            attention_output);

        // ========= MLP =========

        auto mlp_residual = post_attention;

        auto mlp_norm = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        ops::rms_norm(
            mlp_norm,
            post_attention,
            _weights.mlp_norm_w[layer]->tensor,
            _meta.epsilon);

        auto gate = createTensor(
            {token_count, _meta.di},
            _meta.dtype);

        auto up = createTensor(
            {token_count, _meta.di},
            _meta.dtype);

        ops::linear(
            gate,
            mlp_norm,
            _weights.mlp_gate_w[layer]->tensor,
            nullptr);

        ops::linear(
            up,
            mlp_norm,
            _weights.mlp_up_w[layer]->tensor,
            nullptr);

        auto activated = createTensor(
            {token_count, _meta.di},
            _meta.dtype);

        ops::swiglu(
            activated,
            gate,
            up);

        auto down = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        ops::linear(
            down,
            activated,
            _weights.mlp_down_w[layer]->tensor,
            nullptr);

        auto layer_output = createTensor(
            {token_count, _meta.hs},
            _meta.dtype);

        ops::add(
            layer_output,
            mlp_residual,
            down);

        hidden_states = std::move(layer_output);
    }

    // 只需要最后一个 Token 的 logits。
    auto last_hidden = hidden_states->slice(
        0,
        token_count - 1,
        token_count);

    auto normalized_output = createTensor(
        {1, _meta.hs},
        _meta.dtype);

    ops::rms_norm(
        normalized_output,
        last_hidden,
        _weights.out_norm_w->tensor,
        _meta.epsilon);

    auto logits_2d = createTensor(
        {1, _meta.voc},
        _meta.dtype);

    ops::linear(
        logits_2d,
        normalized_output,
        _weights.out_embed->tensor,
        nullptr);

    // 当前 argmax 算子要求输入是一维张量。
    auto logits = logits_2d->view({_meta.voc});

    auto max_index = createTensor(
        {1},
        LLAISYS_DTYPE_I64);

    auto max_value = createTensor(
        {1},
        _meta.dtype);

    ops::argmax(
        max_index,
        max_value,
        logits);

    std::int64_t next_token = -1;

    core::context().setDevice(
        _device,
        _device_id);

    core::context().runtime().api()->memcpy_sync(
        &next_token,
        max_index->data(),
        sizeof(next_token),
        LLAISYS_MEMCPY_D2H);

    return next_token;
}

LlaisysQwen2Weights *Qwen2Model::weights() noexcept {
    return &_weights;
}

std::int64_t Qwen2Model::infer(
    const std::int64_t *token_ids,
    std::size_t ntoken) {

    CHECK_ARGUMENT(token_ids != nullptr, "token IDs must not be null");
    CHECK_ARGUMENT(ntoken > 0, "number of tokens must be positive");
    CHECK_ARGUMENT(ntoken <= _meta.maxseq, "token sequence exceeds model limit");

    // 缓存长度和历史长度应始终保持一致。
    if (_cache_length != _token_history.size()) {
        resetCache();
    }

    // 判断当前输入是否以前一次输入为前缀。
    bool is_continuation =
        _token_history.size() <= ntoken;

    if (is_continuation) {
        is_continuation = std::equal(
            _token_history.begin(),
            _token_history.end(),
            token_ids);
    }

    // 输入不是原序列的延续，说明开始了新对话。
    if (!is_continuation) {
        resetCache();
    }

    // 完全相同的输入不需要重复计算。
    if (
        _cache_length == ntoken
        && _last_prediction >= 0) {

        return _last_prediction;
    }

    const std::size_t start_position =
        _cache_length;

    const std::size_t new_token_count =
        ntoken - start_position;

    CHECK_ARGUMENT(
        new_token_count > 0,
        "no new tokens are available for inference");

    // 按实际序列长度动态创建或扩展缓存。
    ensureCacheCapacity(ntoken);

    const std::int64_t next_token = forward(
        token_ids + start_position,
        start_position,
        new_token_count);

    CHECK_ARGUMENT(
        next_token >= 0
            && static_cast<std::size_t>(next_token)
                   < _meta.voc,
        "predicted token is outside vocabulary");

    // forward 成功后再提交缓存状态。
    _cache_length = ntoken;

    _token_history.assign(
        token_ids,
        token_ids + ntoken);

    _last_prediction = next_token;

    return next_token;
}

} // namespace llaisys::models
