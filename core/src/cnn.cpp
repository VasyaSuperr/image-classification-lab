// Convolutional network: forward pass, backpropagation, training loop.
#include "ic/cnn.h"

#include "ic/gpu.h"
#include "ic/parallel.h"
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <random>
#include "common_types.h"

namespace ic {
namespace {
float Relu(float value) {
    return value > 0.0f ? value : 0.0f;
}

std::size_t Index3(int channel, int y, int x, int size) {
    return (static_cast<std::size_t>(channel) * size + y) * size + x;
}

// максимум у кожному квадраті 2x2 разом з його позицією
void MaxPool2x2(const FloatVec& source, Index batch, int planes, int size,
                int half, FloatVec& pooled, std::vector<int>& argmax) {
    const Index sample_in = AsIndex(planes) * size * size;
    const Index sample_out = AsIndex(planes) * half * half;

    pooled.assign(batch * sample_out, 0.0f);
    argmax.assign(batch * sample_out, 0);

    for (const Index b : Indices(batch)) {
        const float* in = source.data() + b * sample_in;
        for (const int f : Steps(planes)) {
            for (const int y : Steps(half)) {
                for (const int x : Steps(half)) {
                    float best = -1.0f;
                    int best_index = 0;
                    for (const int dy : Steps(2)) {
                        for (const int dx : Steps(2)) {
                            const Index index = Index3(f, y * 2 + dy, x * 2 + dx, size);
                            if (in[index] > best) {
                                best = in[index];
                                best_index = static_cast<int>(index);
                            }
                        }
                    }
                    const Index out = b * sample_out + Index3(f, y, x, half);
                    pooled[out] = best;
                    argmax[out] = best_index;
                }
            }
        }
    }
}

// градієнт повертається лише в позицію максимуму
void ScatterPoolGradient(const FloatVec& activated, const std::vector<int>& argmax,
                         const FloatVec& pooled_delta, Index batch,
                         FloatVec& out) {
    out.assign(activated.size(), 0.0f);
    if (batch == 0) {
        return;
    }

    const Index sample_in = activated.size() / batch;
    const Index sample_out = pooled_delta.size() / batch;

    for (const Index b : Indices(batch)) {
        for (const Index i : Indices(sample_out)) {
            const Index index =
                b * sample_in + AsIndex(argmax[b * sample_out + i]);
            out[index] += activated[index] > 0.0f ? pooled_delta[b * sample_out + i] : 0.0f;
        }
    }
}

}

// перехід від чергування RGBRGB до окремих площин каналів
void InterleavedToPlanar(const float* interleaved, int channels, int size, float* planar) {
    const Index pixels = AsIndex(size) * size;
    for (const Index p : Indices(pixels)) {
        for (const int c : Steps(channels)) {
            planar[AsIndex(c) * pixels + p] =
                interleaved[p * AsIndex(channels) + c];
        }
    }
}

struct CnnClassifier::Activations {
    FloatVec input;
    FloatVec conv_first;
    FloatVec pool_first;
    std::vector<int> pool_first_arg;
    FloatVec conv_second;
    FloatVec pool_second;
    std::vector<int> pool_second_arg;
    FloatVec hidden;
    FloatVec output;
};

struct CnnClassifier::BatchActivations {
    Index batch = 0;
    FloatVec input;
    FloatVec conv_first;
    FloatVec pool_first;
    std::vector<int> pool_first_arg;
    FloatVec conv_second;
    FloatVec pool_second;
    std::vector<int> pool_second_arg;
    FloatVec hidden;
    FloatVec output;
};

CnnClassifier::CnnClassifier(const CnnParams& params) : params_(params) {}

// ініціалізація He: випадкові ваги з масштабом sqrt(2 / входи)
void CnnClassifier::Build(Index class_count) {
    class_count_ = class_count;
    loss_history_.clear();

    const int size = std::max(4, params_.input_size);
    first_size_ = size / 2;
    second_size_ = first_size_ / 2;

    first_.filters = std::max(1, params_.filters_first);
    first_.in_channels = std::max(1, params_.input_channels);
    first_.kernel = std::max(1, params_.kernel | 1);
    first_.weights.resize(AsIndex(first_.filters) * first_.in_channels *
                          first_.kernel * first_.kernel);
    first_.bias.assign(AsIndex(first_.filters), 0.0f);

    second_.filters = std::max(1, params_.filters_second);
    second_.in_channels = first_.filters;
    second_.kernel = first_.kernel;
    second_.weights.resize(AsIndex(second_.filters) * second_.in_channels *
                           second_.kernel * second_.kernel);
    second_.bias.assign(AsIndex(second_.filters), 0.0f);

    const Index flat =
        AsIndex(second_.filters) * second_size_ * second_size_;
    hidden_ = DenseLayer{};
    if (params_.hidden > 0) {
        hidden_.inputs = flat;
        hidden_.outputs = AsIndex(params_.hidden);
        hidden_.weights.resize(hidden_.inputs * hidden_.outputs);
        hidden_.bias.assign(hidden_.outputs, 0.0f);
    }

    dense_.inputs = params_.hidden > 0 ? hidden_.outputs : flat;
    dense_.outputs = class_count;
    dense_.weights.resize(dense_.inputs * dense_.outputs);
    dense_.bias.assign(dense_.outputs, 0.0f);

    std::mt19937 rng(params_.seed);

    const auto fill = [&rng](FloatVec& weights, Index fan_in) {
        const float scale = std::sqrt(2.0f / AsFloat(std::max<Index>(fan_in, 1)));
        std::normal_distribution<float> distribution(0.0f, scale);
        for (float& weight : weights) {
            weight = distribution(rng);
        }
    };

    fill(first_.weights, AsIndex(first_.in_channels) * first_.kernel *
                             first_.kernel);
    fill(second_.weights, AsIndex(second_.in_channels) * second_.kernel *
                              second_.kernel);
    fill(hidden_.weights, hidden_.inputs);
    fill(dense_.weights, dense_.inputs);
}

// одне зображення: згортка, пулінг, згортка, пулінг, прихований шар, softmax
FloatVec CnnClassifier::Forward(const float* input, Activations* activations) const {
    const int size = params_.input_size;
    const int half = first_size_;
    const int quarter = second_size_;
    const int pad = first_.kernel / 2;

    Activations local;
    Activations& state = activations != nullptr ? *activations : local;

    state.input.assign(AsIndex(first_.in_channels) * size * size, 0.0f);
    InterleavedToPlanar(input, first_.in_channels, size, state.input.data());

    state.conv_first.assign(AsIndex(first_.filters) * size * size, 0.0f);
    for (const int f : Steps(first_.filters)) {
        for (const int y : Steps(size)) {
            for (const int x : Steps(size)) {
                float sum = first_.bias[AsIndex(f)];
                for (const int c : Steps(first_.in_channels)) {
                    for (const int ky : Steps(first_.kernel)) {
                        const int iy = y + ky - pad;
                        if (iy < 0 || iy >= size) {
                            continue;
                        }
                        for (const int kx : Steps(first_.kernel)) {
                            const int ix = x + kx - pad;
                            if (ix < 0 || ix >= size) {
                                continue;
                            }
                            const Index weight_index =
                                ((AsIndex(f) * first_.in_channels + c) *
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

    state.pool_first.assign(AsIndex(first_.filters) * half * half, 0.0f);
    state.pool_first_arg.assign(state.pool_first.size(), 0);
    for (const int f : Steps(first_.filters)) {
        for (const int y : Steps(half)) {
            for (const int x : Steps(half)) {
                float best = -1.0f;
                int best_index = 0;
                for (const int dy : Steps(2)) {
                    for (const int dx : Steps(2)) {
                        const Index index = Index3(f, y * 2 + dy, x * 2 + dx, size);
                        if (state.conv_first[index] > best) {
                            best = state.conv_first[index];
                            best_index = static_cast<int>(index);
                        }
                    }
                }
                const Index out = Index3(f, y, x, half);
                state.pool_first[out] = best;
                state.pool_first_arg[out] = best_index;
            }
        }
    }

    const int pad2 = second_.kernel / 2;
    state.conv_second.assign(AsIndex(second_.filters) * half * half, 0.0f);
    for (const int f : Steps(second_.filters)) {
        for (const int y : Steps(half)) {
            for (const int x : Steps(half)) {
                float sum = second_.bias[AsIndex(f)];
                for (const int c : Steps(second_.in_channels)) {
                    for (const int ky : Steps(second_.kernel)) {
                        const int iy = y + ky - pad2;
                        if (iy < 0 || iy >= half) {
                            continue;
                        }
                        for (const int kx : Steps(second_.kernel)) {
                            const int ix = x + kx - pad2;
                            if (ix < 0 || ix >= half) {
                                continue;
                            }
                            const Index weight_index =
                                ((AsIndex(f) * second_.in_channels + c) *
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

    state.pool_second.assign(AsIndex(second_.filters) * quarter * quarter,
                             0.0f);
    state.pool_second_arg.assign(state.pool_second.size(), 0);
    for (const int f : Steps(second_.filters)) {
        for (const int y : Steps(quarter)) {
            for (const int x : Steps(quarter)) {
                float best = -1.0f;
                int best_index = 0;
                for (const int dy : Steps(2)) {
                    for (const int dx : Steps(2)) {
                        const Index index = Index3(f, y * 2 + dy, x * 2 + dx, half);
                        if (state.conv_second[index] > best) {
                            best = state.conv_second[index];
                            best_index = static_cast<int>(index);
                        }
                    }
                }
                const Index out = Index3(f, y, x, quarter);
                state.pool_second[out] = best;
                state.pool_second_arg[out] = best_index;
            }
        }
    }

    state.hidden.clear();
    if (HasHidden()) {
        state.hidden.assign(hidden_.outputs, 0.0f);
        for (const Index o : Indices(hidden_.outputs)) {
            float sum = hidden_.bias[o];
            const float* weight_row = hidden_.weights.data() + o * hidden_.inputs;
            for (Index i = 0; i < hidden_.inputs && i < state.pool_second.size(); ++i) {
                sum += weight_row[i] * state.pool_second[i];
            }
            state.hidden[o] = Relu(sum);
        }
    }
    const FloatVec& read_out = HasHidden() ? state.hidden : state.pool_second;

    FloatVec output(dense_.outputs, 0.0f);
    for (const Index o : Indices(dense_.outputs)) {
        float sum = dense_.bias[o];
        const float* weight_row = dense_.weights.data() + o * dense_.inputs;
        for (Index i = 0; i < dense_.inputs && i < read_out.size(); ++i) {
            sum += weight_row[i] * read_out[i];
        }
        output[o] = sum;
    }
    SoftmaxInPlace(output);

    state.output = output;
    return output;
}

// те саме для цілого пакета на відеокарті
bool CnnClassifier::ForwardBatchOnGpu(const FeatureMatrix& features,
                                      const IndexVec& rows,
                                      BatchActivations& state) const {
    const Index expected = AsIndex(params_.input_channels) *
                                 params_.input_size * params_.input_size;
    if (!GpuEnabled() || rows.empty() || dense_.weights.empty() ||
        features.columns != expected) {
        return false;
    }

    const int size = params_.input_size;
    const int half = first_size_;
    const int quarter = second_size_;
    const Index sample =
        AsIndex(first_.in_channels) * size * size;

    state.batch = rows.size();
    state.input.assign(state.batch * sample, 0.0f);
    for (const Index b : Indices(rows.size())) {
        InterleavedToPlanar(features.Row(rows[b]), first_.in_channels, size,
                            state.input.data() + b * sample);
    }

    state.conv_first.assign(
        state.batch * AsIndex(first_.filters) * size * size, 0.0f);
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
        state.batch * AsIndex(second_.filters) * half * half, 0.0f);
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
    const FloatVec& read_out = HasHidden() ? state.hidden : state.pool_second;

    state.output.assign(state.batch * dense_.outputs, 0.0f);
    if (!GpuDenseForward(read_out.data(), state.batch, dense_.inputs, dense_.weights.data(),
                         dense_.bias.data(), dense_.outputs, state.output.data())) {
        return false;
    }
    for (const Index b : Indices(state.batch)) {
        SoftmaxInPlace(state.output.data() + b * dense_.outputs, dense_.outputs);
    }

    return true;
}

bool CnnClassifier::LossAndGradientOnGpu(const FeatureMatrix& features,
                                         const IndexVec& rows,
                                         Gradients& gradients, float& loss) const {
    BatchActivations state;
    if (!ForwardBatchOnGpu(features, rows, state)) {
        return false;
    }

    const int size = params_.input_size;
    const int half = first_size_;
    const Index batch = state.batch;

    loss = 0.0f;
    FloatVec delta_output(batch * class_count_, 0.0f);
    for (const Index b : Indices(batch)) {
        const int label = features.labels[rows[b]];
        const float* probabilities = state.output.data() + b * class_count_;

        if (label >= 0 && AsIndex(label) < class_count_) {
            loss -= std::log(std::max(probabilities[AsIndex(label)], 1e-12f));
        }
        for (const Index k : Indices(class_count_)) {
            delta_output[b * class_count_ + k] =
                probabilities[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }
    }

    FloatVec delta_pool_second(state.pool_second.size(), 0.0f);
    if (HasHidden()) {
        FloatVec delta_hidden(state.hidden.size(), 0.0f);
        if (!GpuDenseBackward(state.hidden.data(), batch, dense_.inputs, dense_.weights.data(),
                              delta_output.data(), dense_.outputs,
                              gradients.dense.weights.data(), gradients.dense.bias.data(),
                              delta_hidden.data())) {
            return false;
        }
        for (const Index i : Indices(delta_hidden.size())) {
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

    FloatVec delta_conv_second;
    ScatterPoolGradient(state.conv_second, state.pool_second_arg, delta_pool_second, batch,
                        delta_conv_second);

    FloatVec delta_pool_first(state.pool_first.size(), 0.0f);
    if (!GpuConvBackward(state.pool_first.data(), batch, second_.in_channels, half,
                         second_.weights.data(), delta_conv_second.data(), second_.filters,
                         second_.kernel, second_.kernel / 2, gradients.second.weights.data(),
                         gradients.second.bias.data(), delta_pool_first.data())) {
        return false;
    }

    FloatVec delta_conv_first;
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
                                                    const IndexVec& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    BatchActivations state;
    if (!ForwardBatchOnGpu(features, rows, state)) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    std::vector<Prediction> predictions(rows.size());
    for (const Index b : Indices(rows.size())) {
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

// перехресна ентропія та її градієнт для пакета на процесорі
float CnnClassifier::LossAndGradient(const FeatureMatrix& features,
                                     const IndexVec& rows,
                                     Gradients& gradients) const {
    gradients.first = first_;
    gradients.second = second_;
    gradients.hidden = hidden_;
    gradients.dense = dense_;
    const auto zero = [&gradients]() {
        for (FloatVec* values :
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

    for (Index row : rows) {
        const FloatVec output = Forward(features.Row(row), &state);
        const int label = features.labels[row];

        if (label >= 0 && AsIndex(label) < class_count_) {
            loss -= std::log(std::max(output[AsIndex(label)], 1e-12f));
        }

        FloatVec delta_output(class_count_, 0.0f);
        for (const Index k : Indices(class_count_)) {
            delta_output[k] = output[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }

        const auto dense_backward = [](const DenseLayer& layer, DenseLayer& gradient,
                                       const FloatVec& input,
                                       const FloatVec& delta) {
            FloatVec delta_input(layer.inputs, 0.0f);
            for (const Index o : Indices(layer.outputs)) {
                float* gradient_row = gradient.weights.data() + o * layer.inputs;
                for (Index i = 0; i < layer.inputs && i < input.size(); ++i) {
                    gradient_row[i] += delta[o] * input[i];
                    delta_input[i] += delta[o] * layer.weights[o * layer.inputs + i];
                }
                gradient.bias[o] += delta[o];
            }
            return delta_input;
        };

        FloatVec delta_pool_second;
        if (HasHidden()) {
            FloatVec delta_hidden =
                dense_backward(dense_, gradients.dense, state.hidden, delta_output);
            for (const Index i : Indices(delta_hidden.size())) {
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

        FloatVec delta_conv_second(state.conv_second.size(), 0.0f);
        for (const Index i : Indices(delta_pool_second.size())) {
            const float value = state.conv_second[AsIndex(
                state.pool_second_arg[i])];
            delta_conv_second[AsIndex(state.pool_second_arg[i])] +=
                value > 0.0f ? delta_pool_second[i] : 0.0f;
        }

        FloatVec delta_pool_first(state.pool_first.size(), 0.0f);
        for (const int f : Steps(second_.filters)) {
            for (const int y : Steps(half)) {
                for (const int x : Steps(half)) {
                    const float delta = delta_conv_second[Index3(f, y, x, half)];
                    if (delta == 0.0f) {
                        continue;
                    }

                    for (const int c : Steps(second_.in_channels)) {
                        for (const int ky : Steps(second_.kernel)) {
                            const int iy = y + ky - pad2;
                            if (iy < 0 || iy >= half) {
                                continue;
                            }
                            for (const int kx : Steps(second_.kernel)) {
                                const int ix = x + kx - pad2;
                                if (ix < 0 || ix >= half) {
                                    continue;
                                }
                                const Index weight_index =
                                    ((AsIndex(f) * second_.in_channels + c) *
                                         second_.kernel +
                                     ky) *
                                        second_.kernel +
                                    kx;
                                const Index input_index = Index3(c, iy, ix, half);
                                gradients.second.weights[weight_index] +=
                                    delta * state.pool_first[input_index];
                                delta_pool_first[input_index] +=
                                    delta * second_.weights[weight_index];
                            }
                        }
                    }
                    gradients.second.bias[AsIndex(f)] += delta;
                }
            }
        }

        FloatVec delta_conv_first(state.conv_first.size(), 0.0f);
        for (const Index i : Indices(delta_pool_first.size())) {
            const float value =
                state.conv_first[AsIndex(state.pool_first_arg[i])];
            delta_conv_first[AsIndex(state.pool_first_arg[i])] +=
                value > 0.0f ? delta_pool_first[i] : 0.0f;
        }

        for (const int f : Steps(first_.filters)) {
            for (const int y : Steps(size)) {
                for (const int x : Steps(size)) {
                    const float delta = delta_conv_first[Index3(f, y, x, size)];
                    if (delta == 0.0f) {
                        continue;
                    }

                    for (const int c : Steps(first_.in_channels)) {
                        for (const int ky : Steps(first_.kernel)) {
                            const int iy = y + ky - pad;
                            if (iy < 0 || iy >= size) {
                                continue;
                            }
                            for (const int kx : Steps(first_.kernel)) {
                                const int ix = x + kx - pad;
                                if (ix < 0 || ix >= size) {
                                    continue;
                                }
                                const Index weight_index =
                                    ((AsIndex(f) * first_.in_channels + c) *
                                         first_.kernel +
                                     ky) *
                                        first_.kernel +
                                    kx;
                                gradients.first.weights[weight_index] +=
                                    delta * state.input[Index3(c, iy, ix, size)];
                            }
                        }
                    }
                    gradients.first.bias[AsIndex(f)] += delta;
                }
            }
        }

        (void)quarter;
    }

    return FinishGradient(rows.size(), gradients, loss);
}

float CnnClassifier::FinishGradient(Index batch, Gradients& gradients,
                                    float loss) const {
    const float scale = 1.0f / AsFloat(batch);
    loss *= scale;

    const auto finish = [&](FloatVec& gradient, FloatVec& bias,
                            const FloatVec& weights) {
        for (float& value : gradient) {
            value *= scale;
        }
        for (float& value : bias) {
            value *= scale;
        }
        for (const Index i : Indices(weights.size())) {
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

// градієнтний спуск міні-пакетами with momentum
void CnnClassifier::Fit(const FeatureMatrix& features, const IndexVec& rows,
                        Index class_count, const TrainingContext& context) {
    Build(class_count);
    if (rows.empty()) {
        return;
    }

    IndexVec order = rows;
    std::mt19937 rng(params_.seed + 1);
    const int batch_size = std::max(1, params_.batch_size);

    Gradients gradients;

    std::vector<FloatVec> velocity = {
        FloatVec(first_.weights.size(), 0.0f),
        FloatVec(first_.bias.size(), 0.0f),
        FloatVec(second_.weights.size(), 0.0f),
        FloatVec(second_.bias.size(), 0.0f),
        FloatVec(dense_.weights.size(), 0.0f),
        FloatVec(dense_.bias.size(), 0.0f),
        FloatVec(hidden_.weights.size(), 0.0f),
        FloatVec(hidden_.bias.size(), 0.0f)};

    for (const int epoch : Steps(params_.epochs)) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        float epoch_loss = 0.0f;
        int batches = 0;

        for (Index start = 0; start < order.size();
             start += AsIndex(batch_size)) {
            if (context.Cancelled()) {
                break;
            }

            const Index end =
                std::min(start + AsIndex(batch_size), order.size());
            const IndexVec batch(order.begin() + static_cast<long long>(start),
                                                 order.begin() + static_cast<long long>(end));

            epoch_loss += LossAndGradient(features, batch, gradients);
            ++batches;

            const auto apply = [this](FloatVec& weights,
                                      const FloatVec& gradient,
                                      FloatVec& step) {
                for (const Index i : Indices(weights.size())) {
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

        epoch_loss /= AsFloat(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        const std::vector<Prediction> epoch_predictions =
            PredictBatch(features, rows, 1, context);
        Index correct = 0;
        for (Index i = 0; i < rows.size() && i < epoch_predictions.size(); ++i) {
            if (epoch_predictions[i].label == features.labels[rows[i]]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = epoch_loss;
        update.train_accuracy = AsFloat(correct) / AsFloat(rows.size());
        context.ReportEpoch(update);
        context.Report(AsFloat(epoch + 1) / AsFloat(params_.epochs));
    }
}

// усі проміжні карти для режиму пояснення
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

Prediction CnnClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);

    const Index expected =
        AsIndex(params_.input_channels) * params_.input_size *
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
