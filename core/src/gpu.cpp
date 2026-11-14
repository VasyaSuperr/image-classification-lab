// Used when the program is built without CUDA: every call says "not available".
#include "ic/gpu.h"

#include <atomic>

namespace ic {
namespace {
std::atomic<bool> g_enabled{true};

}

bool GpuEnabled() { return g_enabled.load() && GpuStatus().available; }

void SetGpuEnabled(bool enabled) { g_enabled.store(enabled); }

#ifndef IC_WITH_CUDA

const GpuInfo& GpuStatus() {
    static const GpuInfo info = [] {
        GpuInfo value;
        value.detail = "built without CUDA: no nvcc was found when the project was configured";
        return value;
    }();
    return info;
}

bool GpuDistanceMatrix(const float* queries, std::size_t query_rows, const float* train,
                       std::size_t train_rows, std::size_t columns, DistanceMetric metric,
                       float* out) {
    (void)queries;
    (void)query_rows;
    (void)train;
    (void)train_rows;
    (void)columns;
    (void)metric;
    (void)out;
    return false;
}

bool GpuDenseForward(const float* input, std::size_t rows, std::size_t inputs,
                     const float* weights, const float* bias, std::size_t outputs,
                     float* out) {
    (void)input;
    (void)rows;
    (void)inputs;
    (void)weights;
    (void)bias;
    (void)outputs;
    (void)out;
    return false;
}

bool GpuDenseBackward(const float* input, std::size_t rows, std::size_t inputs,
                      const float* weights, const float* delta, std::size_t outputs,
                      float* weight_gradient, float* bias_gradient, float* input_gradient) {
    (void)input;
    (void)rows;
    (void)inputs;
    (void)weights;
    (void)delta;
    (void)outputs;
    (void)weight_gradient;
    (void)bias_gradient;
    (void)input_gradient;
    return false;
}

bool GpuConvForward(const float* input, std::size_t rows, int in_channels, int size,
                    const float* weights, const float* bias, int filters, int kernel,
                    int pad, float* out) {
    (void)input;
    (void)rows;
    (void)in_channels;
    (void)size;
    (void)weights;
    (void)bias;
    (void)filters;
    (void)kernel;
    (void)pad;
    (void)out;
    return false;
}

bool GpuConvBackward(const float* input, std::size_t rows, int in_channels, int size,
                     const float* weights, const float* delta, int filters, int kernel, int pad,
                     float* weight_gradient, float* bias_gradient, float* input_gradient) {
    (void)input;
    (void)rows;
    (void)in_channels;
    (void)size;
    (void)weights;
    (void)delta;
    (void)filters;
    (void)kernel;
    (void)pad;
    (void)weight_gradient;
    (void)bias_gradient;
    (void)input_gradient;
    return false;
}

#endif

}
