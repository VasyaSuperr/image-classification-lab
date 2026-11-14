// Convolutional network: forward pass, backpropagation, training loop.
#include "ic/cnn.h"

#include "ic/gpu.h"
#include "ic/parallel.h"
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace ic {
namespace {
float Relu(float value) {
    return value > 0.0f ? value : 0.0f;
}

std::size_t Index3(int channel, int y, int x, int size) {
    return (static_cast<std::size_t>(channel) * size + y) * size + x;
}

// keep the largest of every 2x2 square and remember where it was
void MaxPool2x2(const std::vector<float>& source, std::size_t batch, int planes, int size,
                int half, std::vector<float>& pooled, std::vector<int>& argmax) {
    const std::size_t sample_in = static_cast<std::size_t>(planes) * size * size;
    const std::size_t sample_out = static_cast<std::size_t>(planes) * half * half;

    pooled.assign(batch * sample_out, 0.0f);
    argmax.assign(batch * sample_out, 0);

    for (std::size_t b = 0; b < batch; ++b) {
        const float* in = source.data() + b * sample_in;
        for (int f = 0; f < planes; ++f) {
            for (int y = 0; y < half; ++y) {
                for (int x = 0; x < half; ++x) {
                    float best = -1.0f;
                    int best_index = 0;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const std::size_t index = Index3(f, y * 2 + dy, x * 2 + dx, size);
                            if (in[index] > best) {
                                best = in[index];
                                best_index = static_cast<int>(index);
                            }
                        }
                    }
                    const std::size_t out = b * sample_out + Index3(f, y, x, half);
                    pooled[out] = best;
                    argmax[out] = best_index;
                }
            }
        }
    }
}

// the gradient goes back only to that largest element
void ScatterPoolGradient(const std::vector<float>& activated, const std::vector<int>& argmax,
                         const std::vector<float>& pooled_delta, std::size_t batch,
                         std::vector<float>& out) {
    out.assign(activated.size(), 0.0f);
    if (batch == 0) {
        return;
    }

    const std::size_t sample_in = activated.size() / batch;
    const std::size_t sample_out = pooled_delta.size() / batch;

    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t i = 0; i < sample_out; ++i) {
            const std::size_t index =
                b * sample_in + static_cast<std::size_t>(argmax[b * sample_out + i]);
            out[index] += activated[index] > 0.0f ? pooled_delta[b * sample_out + i] : 0.0f;
        }
    }
}

}

// pixels come as RGBRGB, convolutions want channel planes
void InterleavedToPlanar(const float* interleaved, int channels, int size, float* planar) {
    const std::size_t pixels = static_cast<std::size_t>(size) * size;
    for (std::size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < channels; ++c) {
            planar[static_cast<std::size_t>(c) * pixels + p] =
                interleaved[p * static_cast<std::size_t>(channels) + c];
        }
    }
}

struct CnnClassifier::Activations {
    std::vector<float> input;
    std::vector<float> conv_first;
    std::vector<float> pool_first;
    std::vector<int> pool_first_arg;
    std::vector<float> conv_second;
    std::vector<float> pool_second;
    std::vector<int> pool_second_arg;
    std::vector<float> hidden;
    std::vector<float> output;
};

struct CnnClassifier::BatchActivations {
    std::size_t batch = 0;
    std::vector<float> input;
    std::vector<float> conv_first;
    std::vector<float> pool_first;
    std::vector<int> pool_first_arg;
    std::vector<float> conv_second;
    std::vector<float> pool_second;
    std::vector<int> pool_second_arg;
    std::vector<float> hidden;
    std::vector<float> output;
};

CnnClassifier::CnnClassifier(const CnnParams& params) : params_(params) {}

// He initialisation: random weights scaled by sqrt(2 / inputs)
void CnnClassifier::Build(std::size_t class_count) {
    class_count_ = class_count;
    loss_history_.clear();

    const int size = std::max(4, params_.input_size);
    first_size_ = size / 2;
    second_size_ = first_size_ / 2;

    first_.filters = std::max(1, params_.filters_first);
    first_.in_channels = std::max(1, params_.input_channels);
    first_.kernel = std::max(1, params_.kernel | 1);
    first_.weights.resize(static_cast<std::size_t>(first_.filters) * first_.in_channels *
                          first_.kernel * first_.kernel);
    first_.bias.assign(static_cast<std::size_t>(first_.filters), 0.0f);

    second_.filters = std::max(1, params_.filters_second);
    second_.in_channels = first_.filters;
    second_.kernel = first_.kernel;
    second_.weights.resize(static_cast<std::size_t>(second_.filters) * second_.in_channels *
                           second_.kernel * second_.kernel);
    second_.bias.assign(static_cast<std::size_t>(second_.filters), 0.0f);

    const std::size_t flat =
        static_cast<std::size_t>(second_.filters) * second_size_ * second_size_;
    hidden_ = DenseLayer{};
    if (params_.hidden > 0) {
        hidden_.inputs = flat;
        hidden_.outputs = static_cast<std::size_t>(params_.hidden);
        hidden_.weights.resize(hidden_.inputs * hidden_.outputs);
        hidden_.bias.assign(hidden_.outputs, 0.0f);
    }

    dense_.inputs = params_.hidden > 0 ? hidden_.outputs : flat;
    dense_.outputs = class_count;
    dense_.weights.resize(dense_.inputs * dense_.outputs);
    dense_.bias.assign(dense_.outputs, 0.0f);

    std::mt19937 rng(params_.seed);

    const auto fill = [&rng](std::vector<float>& weights, std::size_t fan_in) {
        const float scale = std::sqrt(2.0f / static_cast<float>(std::max<std::size_t>(fan_in, 1)));
        std::normal_distribution<float> distribution(0.0f, scale);
        for (float& weight : weights) {
            weight = distribution(rng);
        }
    };

    fill(first_.weights, static_cast<std::size_t>(first_.in_channels) * first_.kernel *
                             first_.kernel);
    fill(second_.weights, static_cast<std::size_t>(second_.in_channels) * second_.kernel *
                              second_.kernel);
    fill(hidden_.weights, hidden_.inputs);
    fill(dense_.weights, dense_.inputs);
}

// one image: conv, pool, conv, pool, hidden, softmax
std::vector<float> CnnClassifier::Forward(const float* input, Activations* activations) const {
    const int size = params_.input_size;
    const int half = first_size_;
    const int quarter = second_size_;
    const int pad = first_.kernel / 2;

    Activations local;
    Activations& state = activations != nullptr ? *activations : local;

    state.input.assign(static_cast<std::size_t>(first_.in_channels) * size * size, 0.0f);
    InterleavedToPlanar(input, first_.in_channels, size, state.input.data());

    state.conv_first.assign(static_cast<std::size_t>(first_.filters) * size * size, 0.0f);
    for (int f = 0; f < first_.filters; ++f) {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                float sum = first_.bias[static_cast<std::size_t>(f)];
                for (int c = 0; c < first_.in_channels; ++c) {
                    for (int ky = 0; ky < first_.kernel; ++ky) {
                        const int iy = y + ky - pad;
                        if (iy < 0 || iy >= size) {
                            continue;
                        }
                        for (int kx = 0; kx < first_.kernel; ++kx) {
                            const int ix = x + kx - pad;
                            if (ix < 0 || ix >= size) {
                                continue;
                            }
                            const std::size_t weight_index =
                                ((static_cast<std::size_t>(f) * first_.in_channels + c) *
                                     first_.kernel +
                                 ky) *
                                    first_.kernel +
                                kx;
                            sum += first_.weights[weight_index] *
                                   state.input[Index3(c, iy, ix, size)];
                        }
                    }
                }
                state.conv_first[Index3(f, y, x, size)] = Relu(sum);
            }
        }
    }

    state.pool_first.assign(static_cast<std::size_t>(first_.filters) * half * half, 0.0f);
    state.pool_first_arg.assign(state.pool_first.size(), 0);
    for (int f = 0; f < first_.filters; ++f) {
        for (int y = 0; y < half; ++y) {
            for (int x = 0; x < half; ++x) {
                float best = -1.0f;
                int best_index = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const std::size_t index = Index3(f, y * 2 + dy, x * 2 + dx, size);
                        if (state.conv_first[index] > best) {
                            best = state.conv_first[index];
                            best_index = static_cast<int>(index);
                        }
                    }
                }
                const std::size_t out = Index3(f, y, x, half);
                state.pool_first[out] = best;
                state.pool_first_arg[out] = best_index;
            }
        }
    }

    const int pad2 = second_.kernel / 2;
    state.conv_second.assign(static_cast<std::size_t>(second_.filters) * half * half, 0.0f);
    for (int f = 0; f < second_.filters; ++f) {
        for (int y = 0; y < half; ++y) {
            for (int x = 0; x < half; ++x) {
                float sum = second_.bias[static_cast<std::size_t>(f)];
                for (int c = 0; c < second_.in_channels; ++c) {
                    for (int ky = 0; ky < second_.kernel; ++ky) {
                        const int iy = y + ky - pad2;
                        if (iy < 0 || iy >= half) {
                            continue;
                        }
                        for (int kx = 0; kx < second_.kernel; ++kx) {
                            const int ix = x + kx - pad2;
                            if (ix < 0 || ix >= half) {
                                continue;
                            }
                            const std::size_t weight_index =
                                ((static_cast<std::size_t>(f) * second_.in_channels + c) *
                                     second_.kernel +
                                 ky) *
                                    second_.kernel +
                                kx;
                            sum += second_.weights[weight_index] *
                                   state.pool_first[Index3(c, iy, ix, half)];
                        }
                    }
                }
                state.conv_second[Index3(f, y, x, half)] = Relu(sum);
            }
        }
    }

    state.pool_second.assign(static_cast<std::size_t>(second_.filters) * quarter * quarter,
                             0.0f);
    state.pool_second_arg.assign(state.pool_second.size(), 0);
    for (int f = 0; f < second_.filters; ++f) {
        for (int y = 0; y < quarter; ++y) {
            for (int x = 0; x < quarter; ++x) {
                float best = -1.0f;
                int best_index = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const std::size_t index = Index3(f, y * 2 + dy, x * 2 + dx, half);
                        if (state.conv_second[index] > best) {
                            best = state.conv_second[index];
                            best_index = static_cast<int>(index);
                        }
                    }
                }
                const std::size_t out = Index3(f, y, x, quarter);
                state.pool_second[out] = best;
                state.pool_second_arg[out] = best_index;
            }
        }
    }

    state.hidden.clear();
    if (HasHidden()) {
        state.hidden.assign(hidden_.outputs, 0.0f);
        for (std::size_t o = 0; o < hidden_.outputs; ++o) {
            float sum = hidden_.bias[o];
            const float* weight_row = hidden_.weights.data() + o * hidden_.inputs;
            for (std::size_t i = 0; i < hidden_.inputs && i < state.pool_second.size(); ++i) {
                sum += weight_row[i] * state.pool_second[i];
            }
            state.hidden[o] = Relu(sum);
        }
    }
    const std::vector<float>& read_out = HasHidden() ? state.hidden : state.pool_second;

    std::vector<float> output(dense_.outputs, 0.0f);
    for (std::size_t o = 0; o < dense_.outputs; ++o) {
        float sum = dense_.bias[o];
        const float* weight_row = dense_.weights.data() + o * dense_.inputs;
        for (std::size_t i = 0; i < dense_.inputs && i < read_out.size(); ++i) {
            sum += weight_row[i] * read_out[i];
        }
        output[o] = sum;
    }
    SoftmaxInPlace(output);

    state.output = output;
    return output;
}

// the same for a whole batch on the GPU
bool CnnClassifier::ForwardBatchOnGpu(const FeatureMatrix& features,
                                      const std::vector<std::size_t>& rows,
                                      BatchActivations& state) const {
    const std::size_t expected = static_cast<std::size_t>(params_.input_channels) *
                                 params_.input_size * params_.input_size;
    if (!GpuEnabled() || rows.empty() || dense_.weights.empty() ||
        features.columns != expected) {
        return false;
    }

    const int size = params_.input_size;
    const int half = first_size_;
    const int quarter = second_size_;
    const std::size_t sample =
        static_cast<std::size_t>(first_.in_channels) * size * size;

    state.batch = rows.size();
    state.input.assign(state.batch * sample, 0.0f);
    for (std::size_t b = 0; b < rows.size(); ++b) {
        InterleavedToPlanar(features.Row(rows[b]), first_.in_channels, size,
                            state.input.data() + b * sample);
    }

    state.conv_first.assign(
        state.batch * static_cast<std::size_t>(first_.filters) * size * size, 0.0f);
    if (!GpuConvForward(state.input.data(), state.batch, first_.in_channels, size,
                        first_.weights.data(), first_.bias.data(), first_.filters,
                        first_.kernel, first_.kernel / 2, state.conv_first.data())) {
        return false;
    }
    for (float& value : state.conv_first) {
        value = Relu(value);
    }

    MaxPool2x2(state.conv_first, state.batch, first_.filters, size, half, state.pool_first,
               state.pool_first_arg);

    state.conv_second.assign(
        state.batch * static_cast<std::size_t>(second_.filters) * half * half, 0.0f);
    if (!GpuConvForward(state.pool_first.data(), state.batch, second_.in_channels, half,
                        second_.weights.data(), second_.bias.data(), second_.filters,
                        second_.kernel, second_.kernel / 2, state.conv_second.data())) {
        return false;
    }
    for (float& value : state.conv_second) {
        value = Relu(value);
    }

    MaxPool2x2(state.conv_second, state.batch, second_.filters, half, quarter,
               state.pool_second, state.pool_second_arg);

    state.hidden.clear();
    if (HasHidden()) {
        state.hidden.assign(state.batch * hidden_.outputs, 0.0f);
        if (!GpuDenseForward(state.pool_second.data(), state.batch, hidden_.inputs,
                             hidden_.weights.data(), hidden_.bias.data(), hidden_.outputs,
                             state.hidden.data())) {
            return false;
        }
        for (float& value : state.hidden) {
            value = Relu(value);
        }
    }
    const std::vector<float>& read_out = HasHidden() ? state.hidden : state.pool_second;

    state.output.assign(state.batch * dense_.outputs, 0.0f);
    if (!GpuDenseForward(read_out.data(), state.batch, dense_.inputs, dense_.weights.data(),
                         dense_.bias.data(), dense_.outputs, state.output.data())) {
        return false;
    }
    for (std::size_t b = 0; b < state.batch; ++b) {
        SoftmaxInPlace(state.output.data() + b * dense_.outputs, dense_.outputs);
    }

    return true;
}

bool CnnClassifier::LossAndGradientOnGpu(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         Gradients& gradients, float& loss) const {
    BatchActivations state;
    if (!ForwardBatchOnGpu(features, rows, state)) {
        return false;
    }

    const int size = params_.input_size;
    const int half = first_size_;
    const std::size_t batch = state.batch;

    loss = 0.0f;
    std::vector<float> delta_output(batch * class_count_, 0.0f);
    for (std::size_t b = 0; b < batch; ++b) {
        const int label = features.labels[rows[b]];
        const float* probabilities = state.output.data() + b * class_count_;

        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            loss -= std::log(std::max(probabilities[static_cast<std::size_t>(label)], 1e-12f));
        }
        for (std::size_t k = 0; k < class_count_; ++k) {
            delta_output[b * class_count_ + k] =
                probabilities[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }
    }

    std::vector<float> delta_pool_second(state.pool_second.size(), 0.0f);
    if (HasHidden()) {
        std::vector<float> delta_hidden(state.hidden.size(), 0.0f);
        if (!GpuDenseBackward(state.hidden.data(), batch, dense_.inputs, dense_.weights.data(),
                              delta_output.data(), dense_.outputs,
                              gradients.dense.weights.data(), gradients.dense.bias.data(),
                              delta_hidden.data())) {
            return false;
        }
        for (std::size_t i = 0; i < delta_hidden.size(); ++i) {
            if (state.hidden[i] <= 0.0f) {
                delta_hidden[i] = 0.0f;
            }
        }
        if (!GpuDenseBackward(state.pool_second.data(), batch, hidden_.inputs,
                              hidden_.weights.data(), delta_hidden.data(), hidden_.outputs,
                              gradients.hidden.weights.data(), gradients.hidden.bias.data(),
                              delta_pool_second.data())) {
            return false;
        }
    } else if (!GpuDenseBackward(state.pool_second.data(), batch, dense_.inputs,
                                 dense_.weights.data(), delta_output.data(), dense_.outputs,
                                 gradients.dense.weights.data(), gradients.dense.bias.data(),
                                 delta_pool_second.data())) {
        return false;
    }

    std::vector<float> delta_conv_second;
    ScatterPoolGradient(state.conv_second, state.pool_second_arg, delta_pool_second, batch,
                        delta_conv_second);

    std::vector<float> delta_pool_first(state.pool_first.size(), 0.0f);
    if (!GpuConvBackward(state.pool_first.data(), batch, second_.in_channels, half,
                         second_.weights.data(), delta_conv_second.data(), second_.filters,
                         second_.kernel, second_.kernel / 2, gradients.second.weights.data(),
                         gradients.second.bias.data(), delta_pool_first.data())) {
        return false;
    }

    std::vector<float> delta_conv_first;
    ScatterPoolGradient(state.conv_first, state.pool_first_arg, delta_pool_first, batch,
                        delta_conv_first);

    if (!GpuConvBackward(state.input.data(), batch, first_.in_channels, size,
                         first_.weights.data(), delta_conv_first.data(), first_.filters,
                         first_.kernel, first_.kernel / 2, gradients.first.weights.data(),
                         gradients.first.bias.data(), nullptr)) {
        return false;
    }

    return true;
}

std::vector<Prediction> CnnClassifier::PredictBatch(const FeatureMatrix& features,
                                                    const std::vector<std::size_t>& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    BatchActivations state;
    if (!ForwardBatchOnGpu(features, rows, state)) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    std::vector<Prediction> predictions(rows.size());
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Prediction& prediction = predictions[b];
        prediction.scores.assign(
            state.output.begin() + static_cast<long long>(b * class_count_),
            state.output.begin() + static_cast<long long>((b + 1) * class_count_));
        prediction.label = static_cast<int>(std::distance(
            prediction.scores.begin(),
            std::max_element(prediction.scores.begin(), prediction.scores.end())));
    }

    return predictions;
}

// cross-entropy and its gradient for a batch, on the CPU
float CnnClassifier::LossAndGradient(const FeatureMatrix& features,
                                     const std::vector<std::size_t>& rows,
                                     Gradients& gradients) const {
    gradients.first = first_;
    gradients.second = second_;
    gradients.hidden = hidden_;
    gradients.dense = dense_;
    const auto zero = [&gradients]() {
        for (std::vector<float>* values :
             {&gradients.first.weights, &gradients.first.bias, &gradients.second.weights,
              &gradients.second.bias, &gradients.hidden.weights, &gradients.hidden.bias,
              &gradients.dense.weights, &gradients.dense.bias}) {
            std::fill(values->begin(), values->end(), 0.0f);
        }
    };
    zero();

    if (rows.empty()) {
        return 0.0f;
    }

    const int size = params_.input_size;
    const int half = first_size_;
    const int quarter = second_size_;
    const int pad = first_.kernel / 2;
    const int pad2 = second_.kernel / 2;

    float loss = 0.0f;
    if (LossAndGradientOnGpu(features, rows, gradients, loss)) {
        return FinishGradient(rows.size(), gradients, loss);
    }

    zero();
    loss = 0.0f;

    Activations state;

    for (std::size_t row : rows) {
        const std::vector<float> output = Forward(features.Row(row), &state);
        const int label = features.labels[row];

        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            loss -= std::log(std::max(output[static_cast<std::size_t>(label)], 1e-12f));
        }

        std::vector<float> delta_output(class_count_, 0.0f);
        for (std::size_t k = 0; k < class_count_; ++k) {
            delta_output[k] = output[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }

        const auto dense_backward = [](const DenseLayer& layer, DenseLayer& gradient,
                                       const std::vector<float>& input,
                                       const std::vector<float>& delta) {
            std::vector<float> delta_input(layer.inputs, 0.0f);
            for (std::size_t o = 0; o < layer.outputs; ++o) {
                float* gradient_row = gradient.weights.data() + o * layer.inputs;
                for (std::size_t i = 0; i < layer.inputs && i < input.size(); ++i) {
                    gradient_row[i] += delta[o] * input[i];
                    delta_input[i] += delta[o] * layer.weights[o * layer.inputs + i];
                }
                gradient.bias[o] += delta[o];
            }
            return delta_input;
        };

        std::vector<float> delta_pool_second;
        if (HasHidden()) {
            std::vector<float> delta_hidden =
                dense_backward(dense_, gradients.dense, state.hidden, delta_output);
            for (std::size_t i = 0; i < delta_hidden.size(); ++i) {
                if (state.hidden[i] <= 0.0f) {
                    delta_hidden[i] = 0.0f;
                }
            }
            delta_pool_second =
                dense_backward(hidden_, gradients.hidden, state.pool_second, delta_hidden);
        } else {
            delta_pool_second =
                dense_backward(dense_, gradients.dense, state.pool_second, delta_output);
        }
        delta_pool_second.resize(state.pool_second.size(), 0.0f);

        std::vector<float> delta_conv_second(state.conv_second.size(), 0.0f);
        for (std::size_t i = 0; i < delta_pool_second.size(); ++i) {
            const float value = state.conv_second[static_cast<std::size_t>(
                state.pool_second_arg[i])];
            delta_conv_second[static_cast<std::size_t>(state.pool_second_arg[i])] +=
                value > 0.0f ? delta_pool_second[i] : 0.0f;
        }

        std::vector<float> delta_pool_first(state.pool_first.size(), 0.0f);
        for (int f = 0; f < second_.filters; ++f) {
            for (int y = 0; y < half; ++y) {
                for (int x = 0; x < half; ++x) {
                    const float delta = delta_conv_second[Index3(f, y, x, half)];
                    if (delta == 0.0f) {
                        continue;
                    }

                    for (int c = 0; c < second_.in_channels; ++c) {
                        for (int ky = 0; ky < second_.kernel; ++ky) {
                            const int iy = y + ky - pad2;
                            if (iy < 0 || iy >= half) {
                                continue;
                            }
                            for (int kx = 0; kx < second_.kernel; ++kx) {
                                const int ix = x + kx - pad2;
                                if (ix < 0 || ix >= half) {
                                    continue;
                                }
                                const std::size_t weight_index =
                                    ((static_cast<std::size_t>(f) * second_.in_channels + c) *
                                         second_.kernel +
                                     ky) *
                                        second_.kernel +
                                    kx;
                                const std::size_t input_index = Index3(c, iy, ix, half);
                                gradients.second.weights[weight_index] +=
                                    delta * state.pool_first[input_index];
                                delta_pool_first[input_index] +=
                                    delta * second_.weights[weight_index];
                            }
                        }
                    }
                    gradients.second.bias[static_cast<std::size_t>(f)] += delta;
                }
            }
        }

        std::vector<float> delta_conv_first(state.conv_first.size(), 0.0f);
        for (std::size_t i = 0; i < delta_pool_first.size(); ++i) {
            const float value =
                state.conv_first[static_cast<std::size_t>(state.pool_first_arg[i])];
            delta_conv_first[static_cast<std::size_t>(state.pool_first_arg[i])] +=
                value > 0.0f ? delta_pool_first[i] : 0.0f;
        }

        for (int f = 0; f < first_.filters; ++f) {
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const float delta = delta_conv_first[Index3(f, y, x, size)];
                    if (delta == 0.0f) {
                        continue;
                    }

                    for (int c = 0; c < first_.in_channels; ++c) {
                        for (int ky = 0; ky < first_.kernel; ++ky) {
                            const int iy = y + ky - pad;
                            if (iy < 0 || iy >= size) {
                                continue;
                            }
                            for (int kx = 0; kx < first_.kernel; ++kx) {
                                const int ix = x + kx - pad;
                                if (ix < 0 || ix >= size) {
                                    continue;
                                }
                                const std::size_t weight_index =
                                    ((static_cast<std::size_t>(f) * first_.in_channels + c) *
                                         first_.kernel +
                                     ky) *
                                        first_.kernel +
                                    kx;
                                gradients.first.weights[weight_index] +=
                                    delta * state.input[Index3(c, iy, ix, size)];
                            }
                        }
                    }
                    gradients.first.bias[static_cast<std::size_t>(f)] += delta;
                }
            }
        }

        (void)quarter;
    }

    return FinishGradient(rows.size(), gradients, loss);
}

float CnnClassifier::FinishGradient(std::size_t batch, Gradients& gradients,
                                    float loss) const {
    const float scale = 1.0f / static_cast<float>(batch);
    loss *= scale;

    const auto finish = [&](std::vector<float>& gradient, std::vector<float>& bias,
                            const std::vector<float>& weights) {
        for (float& value : gradient) {
            value *= scale;
        }
        for (float& value : bias) {
            value *= scale;
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            loss += 0.5f * params_.l2 * weights[i] * weights[i];
            gradient[i] += params_.l2 * weights[i];
        }
    };

    finish(gradients.first.weights, gradients.first.bias, first_.weights);
    finish(gradients.second.weights, gradients.second.bias, second_.weights);
    finish(gradients.hidden.weights, gradients.hidden.bias, hidden_.weights);
    finish(gradients.dense.weights, gradients.dense.bias, dense_.weights);

    return loss;
}

// mini-batch gradient descent with momentum
void CnnClassifier::Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                        std::size_t class_count, const TrainingContext& context) {
    Build(class_count);
    if (rows.empty()) {
        return;
    }

    std::vector<std::size_t> order = rows;
    std::mt19937 rng(params_.seed + 1);
    const int batch_size = std::max(1, params_.batch_size);

    Gradients gradients;

    std::vector<std::vector<float>> velocity = {
        std::vector<float>(first_.weights.size(), 0.0f),
        std::vector<float>(first_.bias.size(), 0.0f),
        std::vector<float>(second_.weights.size(), 0.0f),
        std::vector<float>(second_.bias.size(), 0.0f),
        std::vector<float>(dense_.weights.size(), 0.0f),
        std::vector<float>(dense_.bias.size(), 0.0f),
        std::vector<float>(hidden_.weights.size(), 0.0f),
        std::vector<float>(hidden_.bias.size(), 0.0f)};

    for (int epoch = 0; epoch < params_.epochs; ++epoch) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        float epoch_loss = 0.0f;
        int batches = 0;

        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(batch_size)) {
            if (context.Cancelled()) {
                break;
            }

            const std::size_t end =
                std::min(start + static_cast<std::size_t>(batch_size), order.size());
            const std::vector<std::size_t> batch(order.begin() + static_cast<long long>(start),
                                                 order.begin() + static_cast<long long>(end));

            epoch_loss += LossAndGradient(features, batch, gradients);
            ++batches;

            const auto apply = [this](std::vector<float>& weights,
                                      const std::vector<float>& gradient,
                                      std::vector<float>& step) {
                for (std::size_t i = 0; i < weights.size(); ++i) {
                    step[i] = params_.momentum * step[i] - params_.learning_rate * gradient[i];
                    weights[i] += step[i];
                }
            };

            apply(first_.weights, gradients.first.weights, velocity[0]);
            apply(first_.bias, gradients.first.bias, velocity[1]);
            apply(second_.weights, gradients.second.weights, velocity[2]);
            apply(second_.bias, gradients.second.bias, velocity[3]);
            apply(dense_.weights, gradients.dense.weights, velocity[4]);
            apply(dense_.bias, gradients.dense.bias, velocity[5]);
            apply(hidden_.weights, gradients.hidden.weights, velocity[6]);
            apply(hidden_.bias, gradients.hidden.bias, velocity[7]);
        }

        epoch_loss /= static_cast<float>(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        const std::vector<Prediction> epoch_predictions =
            PredictBatch(features, rows, 1, context);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < rows.size() && i < epoch_predictions.size(); ++i) {
            if (epoch_predictions[i].label == features.labels[rows[i]]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = epoch_loss;
        update.train_accuracy = static_cast<float>(correct) / static_cast<float>(rows.size());
        context.ReportEpoch(update);
        context.Report(static_cast<float>(epoch + 1) / static_cast<float>(params_.epochs));
    }
}

// every intermediate map, for the explanation view
CnnClassifier::Trace CnnClassifier::TraceForward(const float* input) const {
    Trace trace;
    if (dense_.weights.empty()) {
        return trace;
    }
    Activations state;
    trace.output = Forward(input, &state);
    trace.size = params_.input_size;
    trace.half = first_size_;
    trace.quarter = second_size_;
    trace.input = std::move(state.input);
    trace.conv_first = std::move(state.conv_first);
    trace.pool_first = std::move(state.pool_first);
    trace.conv_second = std::move(state.conv_second);
    trace.pool_second = std::move(state.pool_second);
    trace.hidden = std::move(state.hidden);
    return trace;
}

Prediction CnnClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);

    const std::size_t expected =
        static_cast<std::size_t>(params_.input_channels) * params_.input_size *
        params_.input_size;
    if (dense_.weights.empty() || count != expected) {
        return prediction;
    }

    prediction.scores = Forward(features, nullptr);
    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

std::size_t CnnClassifier::ModelSizeBytes() const {
    return (first_.weights.size() + first_.bias.size() + second_.weights.size() +
            second_.bias.size() + hidden_.weights.size() + hidden_.bias.size() +
            dense_.weights.size() + dense_.bias.size()) *
           sizeof(float);
}

}
