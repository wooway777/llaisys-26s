#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace llaisys::core {

// === 线程级 Context 构造：设备发现与优先序 ===
// 非 CPU 设备优先遍历（i=1..COUNT-1），CPU 最后加入。
// 这意味着如果 NVIDIA 设备存在且可用，它会成为当前激活设备而非 CPU。
// 每个设备类型用 vector 存储多个 device_id 对应的 Runtime，实现延迟初始化。
// 当前激活设备用 _current_runtime 跟踪，同一时间只有一个设备激活。
Context::Context() {
    // All device types, put CPU at the end
    std::vector<llaisysDeviceType_t> device_typs;
    for (int i = 1; i < LLAISYS_DEVICE_TYPE_COUNT; i++) {
        device_typs.push_back(static_cast<llaisysDeviceType_t>(i));
    }
    device_typs.push_back(LLAISYS_DEVICE_CPU);

    // Create runtimes for each device type.
    // Activate the first available device. If no other device is available, activate CPU runtime.
    for (auto device_type : device_typs) {
        const LlaisysRuntimeAPI *api_ = llaisysGetRuntimeAPI(device_type);
        int device_count = api_->get_device_count();
        std::vector<Runtime *> runtimes_(device_count);
        for (int device_id = 0; device_id < device_count; device_id++) {

            if (_current_runtime == nullptr) {
                auto runtime = new Runtime(device_type, device_id);
                runtime->_activate();
                runtimes_[device_id] = runtime;
                _current_runtime = runtime;
            }
        }
        _runtime_map[device_type] = runtimes_;
    }
}

Context::~Context() {
    // Destroy current runtime first.
    delete _current_runtime;

    for (auto &runtime_entry : _runtime_map) {
        std::vector<Runtime *> runtimes = runtime_entry.second;
        for (auto runtime : runtimes) {
            if (runtime != nullptr && runtime != _current_runtime) {
                runtime->_activate();
                delete runtime;
            }
        }
        runtimes.clear();
    }
    _current_runtime = nullptr;
    _runtime_map.clear();
}

// === setDevice：设备热切换 ===
// 如果目标设备与当前激活不同，执行 _deactivate→_activate 切换
// runtimes[device_id] 为空时执行延迟初始化（首次访问才创建 Runtime）
// 这实现了 context::setDevice 的懒加载语义
void Context::setDevice(llaisysDeviceType_t device_type, int device_id) {
    // If doest not match the current runtime.
    if (_current_runtime == nullptr || _current_runtime->deviceType() != device_type || _current_runtime->deviceId() != device_id) {
        auto runtimes = _runtime_map[device_type];
        CHECK_ARGUMENT((size_t)device_id < runtimes.size() && device_id >= 0, "invalid device id");
        if (_current_runtime != nullptr) {
            _current_runtime->_deactivate();
        }
        if (runtimes[device_id] == nullptr) {
            runtimes[device_id] = new Runtime(device_type, device_id);
        }
        runtimes[device_id]->_activate();
        _current_runtime = runtimes[device_id];
    }
}

Runtime &Context::runtime() {
    ASSERT(_current_runtime != nullptr, "No runtime is activated, please call setDevice() first.");
    return *_current_runtime;
}

// === thread_local 全局 Context ===
// C++11 thread_local 保证每个线程拥有独立的 Context 实例
// 这是多线程设备管理的根基——线程 A 操作 GPU0 时线程 B 可以操作 GPU1
// context() 函数暴露给全局，是 core::context() 的唯一入口（声明于 core.hpp）
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace llaisys::core
