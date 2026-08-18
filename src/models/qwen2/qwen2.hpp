#pragma once

#include "llaisys/models/qwen2.h"

#include "../../tensor/tensor.hpp"

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llaisys::models {

class Qwen2 {
private:
    using shape_t = std::vector<size_t>;

    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    int _device_id;
    size_t _past_len;
    size_t _cache_capacity;
    std::unordered_map<std::string, shape_t> _expected_shapes;
    std::unordered_map<std::string, tensor_t> _weights;
    std::unordered_set<std::string> _loaded_weights;
    std::vector<std::pair<tensor_t, tensor_t>> _kv_cache;

    void registerWeight(const std::string &name, shape_t shape);
    tensor_t weight(const std::string &name) const;
    tensor_t create(const shape_t &shape, llaisysDataType_t dtype) const;
    void copyWithinDevice(void *destination,
                          const void *source,
                          size_t nbytes) const;
    void copyToHost(void *destination,
                    const void *source,
                    size_t nbytes) const;
    void ensureCacheCapacity(size_t required);
    tensor_t forwardLayer(size_t layer, tensor_t hidden, tensor_t positions);

public:
    Qwen2(const LlaisysQwen2Meta &meta,
          llaisysDeviceType_t device,
          int device_id);

    void loadWeight(const std::string &name, const void *data, size_t nbytes);
    size_t loadedWeightCount() const;
    size_t expectedWeightCount() const;
    void reset();
    int64_t infer(const int64_t *token_ids, size_t ntoken);
};

} // namespace llaisys::models
