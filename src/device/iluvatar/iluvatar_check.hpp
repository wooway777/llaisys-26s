#pragma once

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

// CHECK_ILUVATAR(call): run an Iluvatar CoreX runtime call, report and throw on
// failure. The CoreX SDK (iXcc / libixcudart) is a drop-in replacement for the
// CUDA runtime, so it exposes the same cudaError_t / cudaGetErrorString surface.
#define CHECK_ILUVATAR(call)                                                                   \
    do {                                                                                       \
        cudaError_t err__ = (call);                                                            \
        if (err__ != cudaSuccess) {                                                            \
            std::cerr << "[ILUVATAR ERROR] " << cudaGetErrorString(err__) << " at " << __FILE__ \
                      << ":" << __LINE__ << " in " << __func__ << std::endl;                   \
            throw std::runtime_error(std::string("Iluvatar error: ") + cudaGetErrorString(err__)); \
        }                                                                                      \
    } while (0)
