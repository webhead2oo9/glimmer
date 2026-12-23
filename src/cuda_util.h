#pragma once

#include "common.h"

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        const cudaError_t cuda_err_ = (call);                                                               \
        if (cuda_err_ != cudaSuccess) {                                                                     \
            throw std::runtime_error(glimmer::strfmt("%s:%d: %s failed: %s", __FILE__, __LINE__, #call,     \
                                                     cudaGetErrorString(cuda_err_)));                       \
        }                                                                                                   \
    } while (0)
