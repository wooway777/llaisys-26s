#pragma once
#include "llaisys.h"

#include "../core.hpp"

#include <memory>

namespace llaisys::core {
// === Storage：内存块 + 所有权 RAII ===
// 持有裸指针 _memory（设备或主机内存）和所属 Runtime 引用
// 析构时通过 Runtime::freeStorage 释放内存，确保与分配器匹配
// deviceType()/deviceId() 委托给 _runtime 或返回 CPU（host 时）
// 多个 Tensor 可通过 shared_ptr<Storage> 共享同一内存块

// 1. 裸指针没法自己归还。 
// 设备内存（CUDA）本质就是一个地址, Storage 把这个地址包起来，记下 _size、_is_host、所属_runtime。
// 析构时调用 _runtime.freeStorage(this)，由正确的那块设备、正确的分配器去释放。
// 2. 多个 Tensor 共享一块内存。 
// view/permute/slice 不复制数据，靠的就是 shared_ptr<Storage> 的引用计数
// ——多个 Tensor 指着同一个 Storage。
// 3. " Tensor 在哪个设备"是盖在 Storage 上的戳。 
// 这块内存是谁分配的，就盖谁的戳——create 时 setDevice 到哪、由哪个 Runtime 分配，这个张量就属于哪块设备。
class Storage {
private:
    std::byte *_memory;
    size_t _size;
    Runtime &_runtime;
    bool _is_host;
    Storage(std::byte *memory, size_t size, Runtime &runtime, bool is_host);

public:
    friend class Runtime;
    ~Storage();

    std::byte *memory() const;
    size_t size() const;
    llaisysDeviceType_t deviceType() const;
    int deviceId() const;
    bool isHost() const;
};

}; // namespace llaisys::core
