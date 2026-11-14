// GPU versions of the heaviest operations. Each returns false when the CPU must do the work.
#pragma once

#include "ic/classifier.h"

#include <cstddef>
#include <string>

namespace ic {
struct GpuInfo {
    bool compiled = false;
    bool available = false;
    std::string name;
    std::string detail;
    int compute_major = 0;
    int compute_minor = 0;
    int multiprocessors = 0;
    std::size_t memory_bytes = 0;
};

const GpuInfo& GpuStatus();

bool GpuEnabled();
// can be switched while the program runs
void SetGpuEnabled(bool enabled);

// all query-to-training distances for k-NN
bool GpuDistanceMatrix(const float* queries, std::size_t query_rows, const float* train,
                       std::size_t train_rows, std::size_t columns, DistanceMetric metric,
                       float* out);

// a fully connected layer, forward and backward
bool GpuDenseForward(const float* input, std::size_t rows, std::size_t inputs,
                     const float* weights, const float* bias, std::size_t outputs,
                     float* out);

bool GpuDenseBackward(const float* input, std::size_t rows, std::size_t inputs,
                      const float* weights, const float* delta, std::size_t outputs,
                      float* weight_gradient, float* bias_gradient, float* input_gradient);

// a convolution layer, forward and backward
bool GpuConvForward(const float* input, std::size_t rows, int in_channels, int size,
                    const float* weights, const float* bias, int filters, int kernel,
                    int pad, float* out);

bool GpuConvBackward(const float* input, std::size_t rows, int in_channels, int size,
                     const float* weights, const float* delta, int filters, int kernel, int pad,
                     float* weight_gradient, float* bias_gradient, float* input_gradient);

}
