#pragma once

#include "llaisys/models/qwen2.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../tensor/tensor.hpp"

struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device;
    std::vector<int> device_ids;
    LlaisysQwen2Weights weights{};
    std::vector<llaisys::tensor_t> k_cache;
    std::vector<llaisys::tensor_t> v_cache;
    size_t cache_capacity = 0;
    size_t past_len = 0;
};

namespace llaisys::models {

LlaisysQwen2Model *create(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    const int *device_ids,
    int ndevice);

void destroy(
    LlaisysQwen2Model *model);

LlaisysQwen2Weights *get_weights(
    LlaisysQwen2Model *model);

void reset(
    LlaisysQwen2Model *model);

int64_t infer(
    LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken);

}
