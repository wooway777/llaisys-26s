#pragma once

#include "llaisys.h"

#include "../core.hpp"

#include "../runtime/runtime.hpp"

#include <unordered_map>
#include <vector>

//  Context = 这个线程的一张"设备注册表" + 一个指向"当前激活设备"的指针。                                                                                                          
//  Runtime = 某一块具体设备的资源包（它的函数指针表 + 它的 stream + 它的分配器）。

namespace llaisys::core {
class Context {
private:
    std::unordered_map<llaisysDeviceType_t, std::vector<Runtime *>> _runtime_map;  // 注册表：每种设备 → 一堆 Runtime
    Runtime *_current_runtime;                                                     // 当前指针：此刻"激活"哪块设备
    Context();

public:
    ~Context();

    // Prevent copy
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    // Prevent move
    Context(Context &&) = delete;
    Context &operator=(Context &&) = delete;

    void setDevice(llaisysDeviceType_t device_type, int device_id);
    Runtime &runtime();

    friend Context &context();
};
} // namespace llaisys::core
