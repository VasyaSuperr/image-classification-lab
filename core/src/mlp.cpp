// Multilayer perceptron.
#include "ic/mlp.h"

#include "ic/gpu.h"
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace ic {
namespace {
float Activate(float value, Activation activation) {
    if (activation == Activation::kTanh) {
        return std::tanh(value);
    }
    return value > 0.0f ? value : 0.0f;
}

float ActivationDerivative(float output, Activation activation) {
    if (activation == Activation::kTanh) {
        return 1.0f - output * output;
    }
    return output > 0.0f ? 1.0f : 0.0f;
}

}

const char* ActivationName(Activation activation) {
    return activation == Activation::kTanh ? "tanh" : "ReLU";
}

MlpClassifier::MlpClassifier(const MlpParams& params) : params_(params) {}

// He initialisation for ReLU, Xavier for tanh
void MlpClassifier::Build(std::size_t columns, std::size_t class_count) {
    columns_ = columns;
    class_count_ = class_count;
    layers_.clear();
    loss_history_.clear();

    std::vector<std::size_t> sizes;
    sizes.push_back(columns);
    for (int hidden : params_.hidden_layers) {
        if (hidden > 0) {
            sizes.push_back(static_cast<std::size_t>(hidden));
        }
    }
    sizes.push_back(class_count);

    std::mt19937 rng(params_.seed);

    for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
        Layer layer;
        layer.inputs = sizes[i];
        layer.outputs = sizes[i + 1];
        layer.weights.resize(layer.inputs * layer.outputs);
        layer.bias.assign(layer.outputs, 0.0f);

        const float scale =
            params_.activation == Activation::kTanh
                ? std::sqrt(1.0f / static_cast<float>(layer.inputs))
                : std::sqrt(2.0f / static_cast<float>(layer.inputs));
        std::normal_distribution<float> distribution(0.0f, scale);
        for (float& weight : layer.weights) {
            weight = distribution(rng);
        }

        layers_.push_back(std::move(layer));
    }
}

// layer after layer, softmax at the end
std::vector<float> MlpClassifier::Forward(const float* input,
                                          std::vector<std::vector<float>>* activations) const {
    std::vector<float> current(input, input + columns_);
    if (activations != nullptr) {
        activations->clear();
        activations->push_back(current);
    }

    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        const bool is_output = index + 1 == layers_.size();

        std::vector<float> next(layer.outputs, 0.0f);
        for (std::size_t o = 0; o < layer.outputs; ++o) {
            float sum = layer.bias[o];
            const float* weight_row = layer.weights.data() + o * layer.inputs;
            for (std::size_t i = 0; i < layer.inputs; ++i) {
                sum += weight_row[i] * current[i];
            }
            next[o] = is_output ? sum : Activate(sum, params_.activation);
        }

        if (is_output) {
            SoftmaxInPlace(next);
        }

        current = std::move(next);
        if (activations != nullptr) {
            activations->push_back(current);
        }
    }

    return current;
}

bool MlpClassifier::ForwardBatchOnGpu(const FeatureMatrix& features,
                                      const std::vector<std::size_t>& rows,
                                      std::vector<std::vector<float>>& activations) const {
    if (!GpuEnabled() || layers_.empty() || rows.empty() || features.columns != columns_) {
        return false;
    }

    activations.assign(layers_.size() + 1, std::vector<float>());
    activations[0].resize(rows.size() * columns_);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::copy_n(features.Row(rows[r]), columns_,
                    activations[0].begin() + static_cast<long long>(r * columns_));
    }

    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        std::vector<float>& out = activations[index + 1];
        out.assign(rows.size() * layer.outputs, 0.0f);

        if (!GpuDenseForward(activations[index].data(), rows.size(), layer.inputs,
                             layer.weights.data(), layer.bias.data(), layer.outputs,
                             out.data())) {
            return false;
        }

        if (index + 1 == layers_.size()) {
            for (std::size_t r = 0; r < rows.size(); ++r) {
                SoftmaxInPlace(out.data() + r * layer.outputs, layer.outputs);
            }
        } else {
            for (float& value : out) {
                value = Activate(value, params_.activation);
            }
        }
    }

    return true;
}

bool MlpClassifier::LossAndGradientOnGpu(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         std::vector<Layer>& gradients, float& loss) const {
    std::vector<std::vector<float>> activations;
    if (!ForwardBatchOnGpu(features, rows, activations)) {
        return false;
    }

    const std::size_t batch = rows.size();
    const std::vector<float>& output = activations.back();

    loss = 0.0f;
    std::vector<float> delta(batch * class_count_, 0.0f);
    for (std::size_t r = 0; r < batch; ++r) {
        const int label = features.labels[rows[r]];
        const float* probabilities = output.data() + r * class_count_;

        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            loss -= std::log(std::max(probabilities[static_cast<std::size_t>(label)], 1e-12f));
        }
        for (std::size_t k = 0; k < class_count_; ++k) {
            delta[r * class_count_ + k] =
                probabilities[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }
    }

    std::vector<float> previous;
    for (std::size_t index = layers_.size(); index-- > 0;) {
        const Layer& layer = layers_[index];
        Layer& gradient = gradients[index];
        const bool has_previous = index > 0;

        if (has_previous) {
            previous.assign(batch * layer.inputs, 0.0f);
        }

        if (!GpuDenseBackward(activations[index].data(), batch, layer.inputs,
                              layer.weights.data(), delta.data(), layer.outputs,
                              gradient.weights.data(), gradient.bias.data(),
                              has_previous ? previous.data() : nullptr)) {
            return false;
        }

        if (!has_previous) {
            break;
        }

        const std::vector<float>& inputs = activations[index];
        for (std::size_t i = 0; i < previous.size(); ++i) {
            previous[i] *= ActivationDerivative(inputs[i], params_.activation);
        }
        delta = previous;
    }

    return true;
}

// backpropagation for a batch
float MlpClassifier::LossAndGradient(const FeatureMatrix& features,
                                     const std::vector<std::size_t>& rows,
                                     std::vector<Layer>& gradients) const {
    gradients.clear();
    for (const Layer& layer : layers_) {
        Layer gradient;
        gradient.inputs = layer.inputs;
        gradient.outputs = layer.outputs;
        gradient.weights.assign(layer.weights.size(), 0.0f);
        gradient.bias.assign(layer.bias.size(), 0.0f);
        gradients.push_back(std::move(gradient));
    }

    if (rows.empty() || layers_.empty()) {
        return 0.0f;
    }

    float loss = 0.0f;
    if (LossAndGradientOnGpu(features, rows, gradients, loss)) {
        return FinishGradient(rows.size(), gradients, loss);
    }

    for (Layer& gradient : gradients) {
        std::fill(gradient.weights.begin(), gradient.weights.end(), 0.0f);
        std::fill(gradient.bias.begin(), gradient.bias.end(), 0.0f);
    }
    loss = 0.0f;

    std::vector<std::vector<float>> activations;

    for (std::size_t row : rows) {
        const std::vector<float> output = Forward(features.Row(row), &activations);
        const int label = features.labels[row];

        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            loss -= std::log(std::max(output[static_cast<std::size_t>(label)], 1e-12f));
        }

        std::vector<float> delta(class_count_, 0.0f);
        for (std::size_t k = 0; k < class_count_; ++k) {
            delta[k] = output[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }

        for (std::size_t index = layers_.size(); index-- > 0;) {
            const Layer& layer = layers_[index];
            Layer& gradient = gradients[index];
            const std::vector<float>& inputs = activations[index];

            for (std::size_t o = 0; o < layer.outputs; ++o) {
                float* gradient_row = gradient.weights.data() + o * layer.inputs;
                for (std::size_t i = 0; i < layer.inputs; ++i) {
                    gradient_row[i] += delta[o] * inputs[i];
                }
                gradient.bias[o] += delta[o];
            }

            if (index == 0) {
                break;
            }

            std::vector<float> previous(layer.inputs, 0.0f);
            for (std::size_t i = 0; i < layer.inputs; ++i) {
                float sum = 0.0f;
                for (std::size_t o = 0; o < layer.outputs; ++o) {
                    sum += layer.weights[o * layer.inputs + i] * delta[o];
                }
                previous[i] = sum * ActivationDerivative(inputs[i], params_.activation);
            }
            delta = std::move(previous);
        }
    }

    return FinishGradient(rows.size(), gradients, loss);
}

// average over the batch and add the L2 term
float MlpClassifier::FinishGradient(std::size_t batch, std::vector<Layer>& gradients,
                                    float loss) const {
    const float scale = 1.0f / static_cast<float>(batch);
    loss *= scale;

    for (std::size_t index = 0; index < gradients.size(); ++index) {
        for (float& value : gradients[index].weights) {
            value *= scale;
        }
        for (float& value : gradients[index].bias) {
            value *= scale;
        }

        for (std::size_t i = 0; i < layers_[index].weights.size(); ++i) {
            loss += 0.5f * params_.l2 * layers_[index].weights[i] * layers_[index].weights[i];
            gradients[index].weights[i] += params_.l2 * layers_[index].weights[i];
        }
    }

    return loss;
}

std::vector<Prediction> MlpClassifier::PredictBatch(const FeatureMatrix& features,
                                                    const std::vector<std::size_t>& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    std::vector<std::vector<float>> activations;
    if (!ForwardBatchOnGpu(features, rows, activations)) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    const std::vector<float>& output = activations.back();
    std::vector<Prediction> predictions(rows.size());

    for (std::size_t r = 0; r < rows.size(); ++r) {
        Prediction& prediction = predictions[r];
        prediction.scores.assign(
            output.begin() + static_cast<long long>(r * class_count_),
            output.begin() + static_cast<long long>((r + 1) * class_count_));
        prediction.label = static_cast<int>(std::distance(
            prediction.scores.begin(),
            std::max_element(prediction.scores.begin(), prediction.scores.end())));
    }

    return predictions;
}

// shuffle, take mini-batches, step against the gradient
void MlpClassifier::Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                        std::size_t class_count, const TrainingContext& context) {
    Build(features.columns, class_count);
    if (rows.empty()) {
        return;
    }

    std::vector<std::size_t> order = rows;
    std::mt19937 rng(params_.seed + 1);

    const int batch_size = std::max(1, params_.batch_size);
    std::vector<Layer> gradients;

    for (int epoch = 0; epoch < params_.epochs; ++epoch) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        float epoch_loss = 0.0f;
        int batches = 0;

        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(batch_size)) {
            const std::size_t end =
                std::min(start + static_cast<std::size_t>(batch_size), order.size());
            const std::vector<std::size_t> batch(order.begin() + static_cast<long long>(start),
                                                 order.begin() + static_cast<long long>(end));

            epoch_loss += LossAndGradient(features, batch, gradients);
            ++batches;

            for (std::size_t index = 0; index < layers_.size(); ++index) {
                for (std::size_t i = 0; i < layers_[index].weights.size(); ++i) {
                    layers_[index].weights[i] -=
                        params_.learning_rate * gradients[index].weights[i];
                }
                for (std::size_t i = 0; i < layers_[index].bias.size(); ++i) {
                    layers_[index].bias[i] -= params_.learning_rate * gradients[index].bias[i];
                }
            }
        }

        epoch_loss /= static_cast<float>(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        const std::vector<Prediction> epoch_predictions = PredictBatch(features, rows, 1, context);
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

std::vector<std::vector<float>> MlpClassifier::Trace(const float* input) const {
    std::vector<std::vector<float>> activations;
    if (!layers_.empty()) {
        Forward(input, &activations);
    }
    return activations;
}

Prediction MlpClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (layers_.empty() || count != columns_) {
        return prediction;
    }

    prediction.scores = Forward(features, nullptr);
    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

std::size_t MlpClassifier::ModelSizeBytes() const {
    std::size_t total = 0;
    for (const Layer& layer : layers_) {
        total += (layer.weights.size() + layer.bias.size()) * sizeof(float);
    }
    return total;
}

}
