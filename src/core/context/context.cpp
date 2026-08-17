#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace llaisys::core {

Context::Context() {
    // All device types, put CPU at the end
    std::vector<llaisysDeviceType_t> device_typs;
    for (int i = 1; i < LLAISYS_DEVICE_TYPE_COUNT; i++) {
        device_typs.push_back(static_cast<llaisysDeviceType_t>(i));
    }
    device_typs.push_back(LLAISYS_DEVICE_CPU);

    // Create runtimes for each device type.
    for (auto device_type : device_typs) {
        const LlaisysRuntimeAPI *api_ = llaisysGetRuntimeAPI(device_type);
        int device_count = api_->get_device_count();
        std::vector<Runtime *> runtimes_(device_count, nullptr);
        // 只预创建0号设备，其余延后初始化
        if (device_count > 0) {
            runtimes_[0] = new Runtime(device_type, 0);
            runtimes_[0]->_activate();
            if (_current_runtime == nullptr) {
                _current_runtime = runtimes_[0];
            }
        }
        _runtime_map[device_type] = std::move(runtimes_);
    }
}

Context::~Context() {
    // Destroy all runtimes
    for (auto &entry : _runtime_map) {
        auto &runtimes = entry.second;
        for (Runtime *rt : runtimes) {
            if (rt != nullptr) {
                rt->_deactivate();
                delete rt;
            }
        }
        runtimes.clear();
    }
    _current_runtime = nullptr;
    _runtime_map.clear();
}

void Context::setDevice(llaisysDeviceType_t device_type, int device_id) {
    // 改用引用，不拷贝vector
    auto &runtimes = _runtime_map[device_type];
    CHECK_ARGUMENT(device_id >= 0 && (size_t)device_id < runtimes.size(), "invalid device id");

    // 已有当前设备，直接返回
    if (_current_runtime != nullptr
        && _current_runtime->deviceType() == device_type
        && _current_runtime->deviceId() == device_id) {
        return;
    }

    // 停用旧runtime
    if (_current_runtime != nullptr) {
        _current_runtime->_deactivate();
    }

    // 当前设备未初始化，则新建
    if (runtimes[device_id] == nullptr) {
        runtimes[device_id] = new Runtime(device_type, device_id);
    }

    // 激活并更新当前runtime
    runtimes[device_id]->_activate();
    _current_runtime = runtimes[device_id];
}

Runtime &Context::runtime() {
    ASSERT(_current_runtime != nullptr, "No runtime is activated, please call setDevice() first.");
    return *_current_runtime;
}

// Global API to get thread-local context.
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace llaisys::core
