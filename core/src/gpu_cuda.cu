// CUDA kernels written by hand; no cuBLAS, no cuDNN.

#include "ic/gpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace ic {
namespace {
constexpr int kTile = 16;
constexpr int kReduceThreads = 256;

struct Tile {
    float values[kTile][kTile + 1];
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool Allocate(std::size_t count) {
        count_ = count;
        if (count == 0) {
            return true;
        }
        return cudaMalloc(&pointer_, count * sizeof(float)) == cudaSuccess;
    }

    bool Upload(const float* host, std::size_t count) {
        if (!Allocate(count)) {
            return false;
        }
        if (count == 0) {
            return true;
        }
        return cudaMemcpy(pointer_, host, count * sizeof(float), cudaMemcpyHostToDevice) ==
               cudaSuccess;
    }

    bool Download(float* host) const {
        if (count_ == 0) {
            return true;
        }
        return cudaMemcpy(host, pointer_, count_ * sizeof(float), cudaMemcpyDeviceToHost) ==
               cudaSuccess;
    }

    float* Get() const { return pointer_; }

private:
    float* pointer_ = nullptr;
    std::size_t count_ = 0;
};

bool KernelSucceeded() {
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

int TileCount(std::size_t value) {
    return static_cast<int>((value + kTile - 1) / kTile);
}

template <int Metric>
// one block computes a tile of the distance matrix
__global__ void DistanceKernel(const float* __restrict__ queries,
                               const float* __restrict__ train, float* __restrict__ out,
                               int query_rows, int train_rows, int columns) {
    __shared__ Tile query_tile;
    __shared__ Tile train_tile;

    const int query = blockIdx.y * kTile + threadIdx.y;
    const int neighbour = blockIdx.x * kTile + threadIdx.x;

    float primary = 0.0f;
    float query_norm = 0.0f;
    float train_norm = 0.0f;

    for (int base = 0; base < columns; base += kTile) {
        const int column = base + threadIdx.x;

        const int query_row = blockIdx.y * kTile + threadIdx.y;
        query_tile.values[threadIdx.y][threadIdx.x] =
            (query_row < query_rows && column < columns)
                ? queries[static_cast<std::size_t>(query_row) * columns + column]
                : 0.0f;

        const int train_row = blockIdx.x * kTile + threadIdx.y;
        train_tile.values[threadIdx.x][threadIdx.y] =
            (train_row < train_rows && column < columns)
                ? train[static_cast<std::size_t>(train_row) * columns + column]
                : 0.0f;

        __syncthreads();

        const int span = min(kTile, columns - base);
        for (int k = 0; k < span; ++k) {
            const float a = query_tile.values[threadIdx.y][k];
            const float b = train_tile.values[k][threadIdx.x];

            if (Metric == 0) {
                const float difference = a - b;
                primary += difference * difference;
            } else if (Metric == 1) {
                primary += fabsf(a - b);
            } else {
                primary += a * b;
                query_norm += a * a;
                train_norm += b * b;
            }
        }

        __syncthreads();
    }

    if (query >= query_rows || neighbour >= train_rows) {
        return;
    }

    float result = 0.0f;
    if (Metric == 0) {
        result = sqrtf(primary);
    } else if (Metric == 1) {
        result = primary;
    } else {
        const float denominator = sqrtf(query_norm) * sqrtf(train_norm);
        result = denominator <= 0.0f ? 1.0f : 1.0f - primary / denominator;
    }

    out[static_cast<std::size_t>(query) * train_rows + neighbour] = result;
}

// out = input * weights^T + bias
__global__ void DenseForwardKernel(const float* __restrict__ input,
                                   const float* __restrict__ weights,
                                   const float* __restrict__ bias, float* __restrict__ out,
                                   int rows, int inputs, int outputs) {
    __shared__ Tile input_tile;
    __shared__ Tile weight_tile;

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int output = blockIdx.x * kTile + threadIdx.x;

    float sum = 0.0f;

    for (int base = 0; base < inputs; base += kTile) {
        const int column = base + threadIdx.x;

        const int input_row = blockIdx.y * kTile + threadIdx.y;
        input_tile.values[threadIdx.y][threadIdx.x] =
            (input_row < rows && column < inputs)
                ? input[static_cast<std::size_t>(input_row) * inputs + column]
                : 0.0f;

        const int weight_row = blockIdx.x * kTile + threadIdx.y;
        weight_tile.values[threadIdx.x][threadIdx.y] =
            (weight_row < outputs && column < inputs)
                ? weights[static_cast<std::size_t>(weight_row) * inputs + column]
                : 0.0f;

        __syncthreads();

        const int span = min(kTile, inputs - base);
        for (int k = 0; k < span; ++k) {
            sum += input_tile.values[threadIdx.y][k] * weight_tile.values[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < rows && output < outputs) {
        out[static_cast<std::size_t>(row) * outputs + output] = sum + bias[output];
    }
}

// delta^T * input
__global__ void DenseWeightGradientKernel(const float* __restrict__ input,
                                          const float* __restrict__ delta,
                                          float* __restrict__ weight_gradient, int rows,
                                          int inputs, int outputs) {
    __shared__ Tile delta_tile;
    __shared__ Tile input_tile;

    const int output = blockIdx.y * kTile + threadIdx.y;
    const int input_index = blockIdx.x * kTile + threadIdx.x;

    float sum = 0.0f;

    for (int base = 0; base < rows; base += kTile) {
        const int row = base + threadIdx.y;

        const int delta_column = blockIdx.y * kTile + threadIdx.x;
        delta_tile.values[threadIdx.y][threadIdx.x] =
            (row < rows && delta_column < outputs)
                ? delta[static_cast<std::size_t>(row) * outputs + delta_column]
                : 0.0f;

        const int input_column = blockIdx.x * kTile + threadIdx.x;
        input_tile.values[threadIdx.y][threadIdx.x] =
            (row < rows && input_column < inputs)
                ? input[static_cast<std::size_t>(row) * inputs + input_column]
                : 0.0f;

        __syncthreads();

        const int span = min(kTile, rows - base);
        for (int k = 0; k < span; ++k) {
            sum += delta_tile.values[k][threadIdx.y] * input_tile.values[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (output < outputs && input_index < inputs) {
        weight_gradient[static_cast<std::size_t>(output) * inputs + input_index] += sum;
    }
}

// delta * weights
__global__ void DenseInputGradientKernel(const float* __restrict__ weights,
                                         const float* __restrict__ delta,
                                         float* __restrict__ input_gradient, int rows,
                                         int inputs, int outputs) {
    __shared__ Tile delta_tile;
    __shared__ Tile weight_tile;

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int input_index = blockIdx.x * kTile + threadIdx.x;

    float sum = 0.0f;

    for (int base = 0; base < outputs; base += kTile) {
        const int delta_column = base + threadIdx.x;
        const int delta_row = blockIdx.y * kTile + threadIdx.y;
        delta_tile.values[threadIdx.y][threadIdx.x] =
            (delta_row < rows && delta_column < outputs)
                ? delta[static_cast<std::size_t>(delta_row) * outputs + delta_column]
                : 0.0f;

        const int weight_row = base + threadIdx.y;
        const int weight_column = blockIdx.x * kTile + threadIdx.x;
        weight_tile.values[threadIdx.y][threadIdx.x] =
            (weight_row < outputs && weight_column < inputs)
                ? weights[static_cast<std::size_t>(weight_row) * inputs + weight_column]
                : 0.0f;

        __syncthreads();

        const int span = min(kTile, outputs - base);
        for (int k = 0; k < span; ++k) {
            sum += delta_tile.values[threadIdx.y][k] * weight_tile.values[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < rows && input_index < inputs) {
        input_gradient[static_cast<std::size_t>(row) * inputs + input_index] = sum;
    }
}

__global__ void DenseBiasGradientKernel(const float* __restrict__ delta,
                                        float* __restrict__ bias_gradient, int rows,
                                        int outputs) {
    const int output = blockIdx.x * blockDim.x + threadIdx.x;
    if (output >= outputs) {
        return;
    }

    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
        sum += delta[static_cast<std::size_t>(row) * outputs + output];
    }
    bias_gradient[output] += sum;
}

// one thread per output pixel
__global__ void ConvForwardKernel(const float* __restrict__ input,
                                  const float* __restrict__ weights,
                                  const float* __restrict__ bias, float* __restrict__ out,
                                  int in_channels, int size, int filters, int kernel, int pad,
                                  int out_size) {
    extern __shared__ float filter_weights[];

    const int plane = blockIdx.z;
    const int filter = plane % filters;
    const int row = plane / filters;
    const int patch = in_channels * kernel * kernel;

    for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < patch;
         i += blockDim.x * blockDim.y) {
        filter_weights[i] = weights[static_cast<std::size_t>(filter) * patch + i];
    }
    __syncthreads();

    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_size || oy >= out_size) {
        return;
    }

    const float* image =
        input + static_cast<std::size_t>(row) * in_channels * size * size;

    float sum = bias[filter];
    for (int c = 0; c < in_channels; ++c) {
        const float* channel = image + static_cast<std::size_t>(c) * size * size;
        const float* plane_weights = filter_weights + c * kernel * kernel;
        for (int ky = 0; ky < kernel; ++ky) {
            const int iy = oy + ky - pad;
            if (iy < 0 || iy >= size) {
                continue;
            }
            for (int kx = 0; kx < kernel; ++kx) {
                const int ix = ox + kx - pad;
                if (ix < 0 || ix >= size) {
                    continue;
                }
                sum += channel[iy * size + ix] * plane_weights[ky * kernel + kx];
            }
        }
    }

    out[(static_cast<std::size_t>(row) * filters + filter) * out_size * out_size +
        oy * out_size + ox] = sum;
}

// one block per filter weight, summed over the batch
__global__ void ConvWeightGradientKernel(const float* __restrict__ input,
                                         const float* __restrict__ delta,
                                         float* __restrict__ weight_gradient, int rows,
                                         int in_channels, int size, int filters, int kernel,
                                         int pad, int out_size) {
    __shared__ float scratch[kReduceThreads];

    const int index = blockIdx.x;
    const int kx = index % kernel;
    const int ky = (index / kernel) % kernel;
    const int channel = (index / (kernel * kernel)) % in_channels;
    const int filter = index / (kernel * kernel * in_channels);

    const long long plane = static_cast<long long>(out_size) * out_size;
    const long long total = static_cast<long long>(rows) * plane;

    float sum = 0.0f;
    for (long long t = threadIdx.x; t < total; t += blockDim.x) {
        const int ox = static_cast<int>(t % out_size);
        const int oy = static_cast<int>((t / out_size) % out_size);
        const int row = static_cast<int>(t / plane);

        const int iy = oy + ky - pad;
        const int ix = ox + kx - pad;
        if (iy < 0 || iy >= size || ix < 0 || ix >= size) {
            continue;
        }

        const float d =
            delta[(static_cast<std::size_t>(row) * filters + filter) * out_size * out_size +
                  oy * out_size + ox];
        const float v =
            input[(static_cast<std::size_t>(row) * in_channels + channel) * size * size +
                  iy * size + ix];
        sum += d * v;
    }

    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        weight_gradient[index] += scratch[0];
    }
}

__global__ void ConvBiasGradientKernel(const float* __restrict__ delta,
                                       float* __restrict__ bias_gradient, int rows,
                                       int filters, int out_size) {
    __shared__ float scratch[kReduceThreads];

    const int filter = blockIdx.x;
    const long long plane = static_cast<long long>(out_size) * out_size;
    const long long total = static_cast<long long>(rows) * plane;

    float sum = 0.0f;
    for (long long t = threadIdx.x; t < total; t += blockDim.x) {
        const long long offset = t % plane;
        const long long row = t / plane;
        sum += delta[(row * filters + filter) * plane + offset];
    }

    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        bias_gradient[filter] += scratch[0];
    }
}

// the error passed back to the layer below
__global__ void ConvInputGradientKernel(const float* __restrict__ weights,
                                        const float* __restrict__ delta,
                                        float* __restrict__ input_gradient, int rows,
                                        int in_channels, int size, int filters, int kernel,
                                        int pad, int out_size) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(rows) * in_channels * size * size;
    if (index >= total) {
        return;
    }

    const int x = static_cast<int>(index % size);
    const int y = static_cast<int>((index / size) % size);
    const int channel = static_cast<int>((index / (static_cast<std::size_t>(size) * size)) %
                                         in_channels);
    const int row = static_cast<int>(
        index / (static_cast<std::size_t>(in_channels) * size * size));

    float sum = 0.0f;
    for (int filter = 0; filter < filters; ++filter) {
        for (int ky = 0; ky < kernel; ++ky) {
            const int oy = y - ky + pad;
            if (oy < 0 || oy >= out_size) {
                continue;
            }
            for (int kx = 0; kx < kernel; ++kx) {
                const int ox = x - kx + pad;
                if (ox < 0 || ox >= out_size) {
                    continue;
                }
                sum += delta[(static_cast<std::size_t>(row) * filters + filter) * out_size *
                                 out_size +
                             oy * out_size + ox] *
                       weights[((static_cast<std::size_t>(filter) * in_channels + channel) *
                                    kernel +
                                ky) *
                                   kernel +
                               kx];
            }
        }
    }

    input_gradient[index] = sum;
}

// is there a device and does it answer
GpuInfo Probe() {
    GpuInfo info;
    info.compiled = true;

    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        info.detail = std::string("no usable device: ") + cudaGetErrorString(status);
        return info;
    }
    if (count == 0) {
        info.detail = "the CUDA runtime reports no device";
        return info;
    }

    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
        info.detail = "the device refused to describe itself";
        return info;
    }

    int driver = 0;
    int runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);

    char detail[160];
    std::snprintf(detail, sizeof(detail), "driver %d.%d, runtime %d.%d, %d SMs", driver / 1000,
                  (driver % 1000) / 10, runtime / 1000, (runtime % 1000) / 10,
                  properties.multiProcessorCount);

    info.available = true;
    info.name = properties.name;
    info.detail = detail;
    info.compute_major = properties.major;
    info.compute_minor = properties.minor;
    info.multiprocessors = properties.multiProcessorCount;
    info.memory_bytes = properties.totalGlobalMem;
    return info;
}

}

const GpuInfo& GpuStatus() {
    static const GpuInfo info = Probe();
    return info;
}

// copy in, run, copy out; false on any error
bool GpuDistanceMatrix(const float* queries, std::size_t query_rows, const float* train,
                       std::size_t train_rows, std::size_t columns, DistanceMetric metric,
                       float* out) {
    if (!GpuStatus().available || query_rows == 0 || train_rows == 0 || columns == 0) {
        return false;
    }

    DeviceBuffer device_queries;
    DeviceBuffer device_train;
    DeviceBuffer device_out;
    if (!device_queries.Upload(queries, query_rows * columns) ||
        !device_train.Upload(train, train_rows * columns) ||
        !device_out.Allocate(query_rows * train_rows)) {
        return false;
    }

    const dim3 threads(kTile, kTile);
    const dim3 blocks(TileCount(train_rows), TileCount(query_rows));
    const int q = static_cast<int>(query_rows);
    const int t = static_cast<int>(train_rows);
    const int c = static_cast<int>(columns);

    switch (metric) {
        case DistanceMetric::kManhattan:
            DistanceKernel<1><<<blocks, threads>>>(device_queries.Get(), device_train.Get(),
                                                   device_out.Get(), q, t, c);
            break;
        case DistanceMetric::kCosine:
            DistanceKernel<2><<<blocks, threads>>>(device_queries.Get(), device_train.Get(),
                                                   device_out.Get(), q, t, c);
            break;
        case DistanceMetric::kEuclidean:
        default:
            DistanceKernel<0><<<blocks, threads>>>(device_queries.Get(), device_train.Get(),
                                                   device_out.Get(), q, t, c);
            break;
    }

    return KernelSucceeded() && device_out.Download(out);
}

bool GpuDenseForward(const float* input, std::size_t rows, std::size_t inputs,
                     const float* weights, const float* bias, std::size_t outputs,
                     float* out) {
    if (!GpuStatus().available || rows == 0 || inputs == 0 || outputs == 0) {
        return false;
    }

    DeviceBuffer device_input;
    DeviceBuffer device_weights;
    DeviceBuffer device_bias;
    DeviceBuffer device_out;
    if (!device_input.Upload(input, rows * inputs) ||
        !device_weights.Upload(weights, outputs * inputs) ||
        !device_bias.Upload(bias, outputs) || !device_out.Allocate(rows * outputs)) {
        return false;
    }

    const dim3 threads(kTile, kTile);
    const dim3 blocks(TileCount(outputs), TileCount(rows));
    DenseForwardKernel<<<blocks, threads>>>(
        device_input.Get(), device_weights.Get(), device_bias.Get(), device_out.Get(),
        static_cast<int>(rows), static_cast<int>(inputs), static_cast<int>(outputs));

    return KernelSucceeded() && device_out.Download(out);
}

bool GpuDenseBackward(const float* input, std::size_t rows, std::size_t inputs,
                      const float* weights, const float* delta, std::size_t outputs,
                      float* weight_gradient, float* bias_gradient, float* input_gradient) {
    if (!GpuStatus().available || rows == 0 || inputs == 0 || outputs == 0) {
        return false;
    }

    DeviceBuffer device_input;
    DeviceBuffer device_delta;
    DeviceBuffer device_weight_gradient;
    DeviceBuffer device_bias_gradient;
    if (!device_input.Upload(input, rows * inputs) ||
        !device_delta.Upload(delta, rows * outputs) ||
        !device_weight_gradient.Upload(weight_gradient, outputs * inputs) ||
        !device_bias_gradient.Upload(bias_gradient, outputs)) {
        return false;
    }

    const int r = static_cast<int>(rows);
    const int i = static_cast<int>(inputs);
    const int o = static_cast<int>(outputs);

    const dim3 threads(kTile, kTile);
    DenseWeightGradientKernel<<<dim3(TileCount(inputs), TileCount(outputs)), threads>>>(
        device_input.Get(), device_delta.Get(), device_weight_gradient.Get(), r, i, o);

    const int bias_blocks = static_cast<int>((outputs + 255) / 256);
    DenseBiasGradientKernel<<<bias_blocks, 256>>>(device_delta.Get(),
                                                  device_bias_gradient.Get(), r, o);

    DeviceBuffer device_weights;
    DeviceBuffer device_input_gradient;
    if (input_gradient != nullptr) {
        if (!device_weights.Upload(weights, outputs * inputs) ||
            !device_input_gradient.Allocate(rows * inputs)) {
            return false;
        }
        DenseInputGradientKernel<<<dim3(TileCount(inputs), TileCount(rows)), threads>>>(
            device_weights.Get(), device_delta.Get(), device_input_gradient.Get(), r, i, o);
    }

    if (!KernelSucceeded()) {
        return false;
    }
    if (!device_weight_gradient.Download(weight_gradient) ||
        !device_bias_gradient.Download(bias_gradient)) {
        return false;
    }
    if (input_gradient != nullptr && !device_input_gradient.Download(input_gradient)) {
        return false;
    }
    return true;
}

bool GpuConvForward(const float* input, std::size_t rows, int in_channels, int size,
                    const float* weights, const float* bias, int filters, int kernel,
                    int pad, float* out) {
    const int out_size = size + 2 * pad - kernel + 1;
    if (!GpuStatus().available || rows == 0 || in_channels <= 0 || filters <= 0 ||
        out_size <= 0) {
        return false;
    }

    const std::size_t patch = static_cast<std::size_t>(in_channels) * kernel * kernel;
    const std::size_t image = static_cast<std::size_t>(in_channels) * size * size;
    const std::size_t plane = static_cast<std::size_t>(filters) * out_size * out_size;

    DeviceBuffer device_input;
    DeviceBuffer device_weights;
    DeviceBuffer device_bias;
    DeviceBuffer device_out;
    if (!device_input.Upload(input, rows * image) ||
        !device_weights.Upload(weights, static_cast<std::size_t>(filters) * patch) ||
        !device_bias.Upload(bias, static_cast<std::size_t>(filters)) ||
        !device_out.Allocate(rows * plane)) {
        return false;
    }

    const dim3 threads(kTile, kTile);
    const std::size_t chunk = std::max<std::size_t>(1, 65535u / static_cast<unsigned>(filters));

    for (std::size_t start = 0; start < rows; start += chunk) {
        const std::size_t count = std::min(chunk, rows - start);
        const dim3 blocks(TileCount(static_cast<std::size_t>(out_size)),
                          TileCount(static_cast<std::size_t>(out_size)),
                          static_cast<unsigned>(count * filters));
        ConvForwardKernel<<<blocks, threads, patch * sizeof(float)>>>(
            device_input.Get() + start * image, device_weights.Get(), device_bias.Get(),
            device_out.Get() + start * plane, in_channels, size, filters, kernel, pad,
            out_size);
    }

    return KernelSucceeded() && device_out.Download(out);
}

bool GpuConvBackward(const float* input, std::size_t rows, int in_channels, int size,
                     const float* weights, const float* delta, int filters, int kernel, int pad,
                     float* weight_gradient, float* bias_gradient, float* input_gradient) {
    const int out_size = size + 2 * pad - kernel + 1;
    if (!GpuStatus().available || rows == 0 || in_channels <= 0 || filters <= 0 ||
        out_size <= 0) {
        return false;
    }

    const std::size_t weight_count =
        static_cast<std::size_t>(filters) * in_channels * kernel * kernel;
    const std::size_t image = static_cast<std::size_t>(in_channels) * size * size;
    const std::size_t plane = static_cast<std::size_t>(filters) * out_size * out_size;

    DeviceBuffer device_input;
    DeviceBuffer device_delta;
    DeviceBuffer device_weight_gradient;
    DeviceBuffer device_bias_gradient;
    if (!device_input.Upload(input, rows * image) ||
        !device_delta.Upload(delta, rows * plane) ||
        !device_weight_gradient.Upload(weight_gradient, weight_count) ||
        !device_bias_gradient.Upload(bias_gradient, static_cast<std::size_t>(filters))) {
        return false;
    }

    const int r = static_cast<int>(rows);
    ConvWeightGradientKernel<<<static_cast<int>(weight_count), kReduceThreads>>>(
        device_input.Get(), device_delta.Get(), device_weight_gradient.Get(), r, in_channels,
        size, filters, kernel, pad, out_size);
    ConvBiasGradientKernel<<<filters, kReduceThreads>>>(
        device_delta.Get(), device_bias_gradient.Get(), r, filters, out_size);

    DeviceBuffer device_weights;
    DeviceBuffer device_input_gradient;
    if (input_gradient != nullptr) {
        if (!device_weights.Upload(weights, weight_count) ||
            !device_input_gradient.Allocate(rows * image)) {
            return false;
        }
        const std::size_t total = rows * image;
        const int blocks = static_cast<int>((total + 255) / 256);
        ConvInputGradientKernel<<<blocks, 256>>>(
            device_weights.Get(), device_delta.Get(), device_input_gradient.Get(), r,
            in_channels, size, filters, kernel, pad, out_size);
    }

    if (!KernelSucceeded()) {
        return false;
    }
    if (!device_weight_gradient.Download(weight_gradient) ||
        !device_bias_gradient.Download(bias_gradient)) {
        return false;
    }
    if (input_gradient != nullptr && !device_input_gradient.Download(input_gradient)) {
        return false;
    }
    return true;
}

}
