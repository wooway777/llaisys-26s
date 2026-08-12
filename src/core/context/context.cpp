#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace llaisys::core {

Context::Context() : _current_runtime(nullptr) {
    auto &cpu_runtimes = _runtime_map[LLAISYS_DEVICE_CPU];
    cpu_runtimes.resize(1, nullptr);
    cpu_runtimes[0] = new Runtime(LLAISYS_DEVICE_CPU, 0);
    cpu_runtimes[0]->_activate();
    _current_runtime = cpu_runtimes[0];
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

void Context::setDevice(llaisysDeviceType_t device_type, int device_id) {
    // If doest not match the current runtime.
    if (_current_runtime == nullptr || _current_runtime->deviceType() != device_type || _current_runtime->deviceId() != device_id) {
        auto &runtimes = _runtime_map[device_type];
        if (runtimes.empty()) {
            const LlaisysRuntimeAPI *api_ = llaisysGetRuntimeAPI(device_type);
            int device_count = api_->get_device_count();
            runtimes.resize(device_count, nullptr);
        }
        CHECK_ARGUMENT(device_id >= 0 && static_cast<size_t>(device_id) < runtimes.size(), "invalid device id");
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

// Global API to get thread-local context.
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace llaisys::core
