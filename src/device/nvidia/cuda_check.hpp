#pragma once

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

// CHECK_CUDA(call): run a CUDA runtime call, report and throw on failure.
#define CHECK_CUDA(call)                                                                       \
    do {                                                                                       \
        cudaError_t err__ = (call);                                                            \
        if (err__ != cudaSuccess) {                                                            \
            std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err__) << " at " << __FILE__    \
                      << ":" << __LINE__ << " in " << __func__ << std::endl;                   \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
        }                                                                                      \
    } while (0)
