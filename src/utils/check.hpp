#include <iostream>
#include <stdexcept>

#define EXCEPTION_LOCATION_MSG \
    " from " << __func__ << " at " << __FILE__ << ":" << __LINE__ << "."

#define EXCEPTION_UNSUPPORTED_DEVICE                                                      \
    do {                                                                                  \
        std::cerr << "[ERROR] Unsupported device" << EXCEPTION_LOCATION_MSG << std::endl; \
        throw std::runtime_error("Unsupported device");                                   \
    } while (0)

#define EXCEPTION_UNSUPPORTED_DATATYPE(DT__)              \
    do {                                                  \
        std::cerr << "[ERROR] Unsupported data type: "    \
                  << llaisys::utils::dtype_to_str(DT__)   \
                  << EXCEPTION_LOCATION_MSG << std::endl; \
        throw std::runtime_error("Unsupported device");   \
    } while (0)
// ============ 错误检查宏体系 ============
// 四类职责分离：
//   CHECK_ARGUMENT   — 外部参数合法性（用户错误 → invalid_argument）
//   ASSERT           — 内部状态正确性（开发者错误 → runtime_error）
//   TO_BE_IMPLEMENTED — 桩代码标记（未实现功能）
//   CHECK_SAME_*      — 张量一致性检查（shape/dtype/device）
// 所有宏输出文件名+行号+函数名，便于快速定位错误来源
#define CHECK_ARGUMENT(condition, message)                                                 \
    do {                                                                                   \
        if (!(condition)) {                                                                \
            std::cerr << "[ERROR] Invalid argument: " << message << EXCEPTION_LOCATION_MSG \
                      << std::endl;                                                        \
            throw std::invalid_argument(message);                                          \
        }                                                                                  \
    } while (0)

#define ASSERT(condition, message)                            \
    do {                                                      \
        if (!(condition)) {                                   \
            std::cerr << "[ERROR] " << message << std::endl   \
                      << "Assertion failed: " << #condition   \
                      << EXCEPTION_LOCATION_MSG << std::endl; \
            throw std::runtime_error("Assertion failed");     \
        }                                                     \
    } while (0)

#define TO_BE_IMPLEMENTED()                                                                   \
    do {                                                                                      \
        std::cerr << "[ERROR] Unimplemented function" << EXCEPTION_LOCATION_MSG << std::endl; \
        throw std::runtime_error("Unimplemented function");                                   \
    } while (0)

#define CHECK_SAME(ERR, FIRST, ...)                \
    do {                                           \
        for (const auto &arg___ : {__VA_ARGS__}) { \
            if (FIRST != arg___) {                 \
                { ERR; }                           \
            }                                      \
        }                                          \
    } while (0)

#define EXCEPTION_SHAPE_MISMATCH                                                       \
    do {                                                                               \
        std::cerr << "[ERROR] Shapes mismatch" << EXCEPTION_LOCATION_MSG << std::endl; \
        throw std::invalid_argument("Shapes mismatch");                                \
    } while (0)

#define CHECK_SAME_SHAPE(FIRST, ...) \
    CHECK_SAME(EXCEPTION_SHAPE_MISMATCH, FIRST, __VA_ARGS__)

#define EXCEPTION_DATATYPE_MISMATCH                                                       \
    do {                                                                                  \
        std::cerr << "[ERROR] Datatypes mismatch" << EXCEPTION_LOCATION_MSG << std::endl; \
        throw std::invalid_argument("Datatypes mismatch");                                \
    } while (0)

#define CHECK_SAME_DTYPE(FIRST, ...) \
    CHECK_SAME(EXCEPTION_DATATYPE_MISMATCH, FIRST, __VA_ARGS__)

#define EXCEPTION_DEVICE_MISMATCH                                                     \
    do {                                                                              \
        std::cerr << "[ERROR] Input tensors must be on the same device!" << std::endl \
                  << "Device mismatch" << EXCEPTION_LOCATION_MSG << std::endl;        \
        throw std::runtime_error("device mismatch");                                  \
    } while (0)

#define CHECK_SAME_DEVICE(FIRST, ...)                            \
    do {                                                         \
        for (const auto &tensor___ : {__VA_ARGS__}) {            \
            if (FIRST->deviceType() != tensor___->deviceType()   \
                || FIRST->deviceId() != tensor___->deviceId()) { \
                { EXCEPTION_DEVICE_MISMATCH; }                   \
            }                                                    \
        }                                                        \
    } while (0)
