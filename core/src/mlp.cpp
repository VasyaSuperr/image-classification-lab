// Multilayer perceptron.
#include "ic/mlp.h"

#include "ic/gpu.h"
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <random>
#include "common_types.h"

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

// ініціалізація He для ReLU та Xavier для tanh
void MlpClassifier::Build(Index columns, Index class_count) {
    columns_ = columns;
    class_count_ = class_count;
    layers_.clear();
    loss_history_.clear();

    IndexVec sizes;
    sizes.push_back(columns);
    for (int hidden : params_.hidden_layers) {
        if (hidden > 0) {
            sizes.push_back(AsIndex(hidden));
        }
    }
    sizes.push_back(class_count);

    std::mt19937 rng(params_.seed);

    for (Index i = 0; i + 1 < sizes.size(); ++i) {
        Layer layer;
        layer.inputs = sizes[i];
        layer.outputs = sizes[i + 1];
        layer.weights.resize(layer.inputs * layer.outputs);
        layer.bias.assign(layer.outputs, 0.0f);

        const float scale =
            params_.activation == Activation::kTanh
                ? std::sqrt(1.0f / AsFloat(layer.inputs))
                : std::sqrt(2.0f / AsFloat(layer.inputs));
        std::normal_distribution<float> distribution(0.0f, scale);
        for (float& weight : layer.weights) {
            weight = distribution(rng);
        }

        layers_.push_back(std::move(layer));
    }
}

// пошаровий прямий прохід, наприкінці softmax
FloatVec MlpClassifier::Forward(const float* input,
                                          std::vector<FloatVec>* activations) const {
    FloatVec current(input, input + columns_);
    if (activations != nullptr) {
        activations->clear();
        activations->push_back(current);
    }

    for (const Index index : Indices(layers_.size())) {
        const Layer& layer = layers_[index];
        const bool is_output = index + 1 == layers_.size();

        FloatVec next(layer.outputs, 0.0f);
        for (const Index o : Indices(layer.outputs)) {
            float sum = layer.bias[o];
            const float* weight_row = layer.weights.data() + o * layer.inputs;
            for (const Index i : Indices(layer.inputs)) {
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
                                      const IndexVec& rows,
                                      std::vector<FloatVec>& activations) const {
    if (!GpuEnabled() || layers_.empty() || rows.empty() || features.columns != columns_) {
        return false;
    }

    activations.assign(layers_.size() + 1, FloatVec());
    activations[0].resize(rows.size() * columns_);
    for (const Index r : Indices(rows.size())) {
        std::copy_n(features.Row(rows[r]), columns_,
                    activations[0].begin() + static_cast<long long>(r * columns_));
    }

    for (const Index index : Indices(layers_.size())) {
        const Layer& layer = layers_[index];
        FloatVec& out = activations[index + 1];
        out.assign(rows.size() * layer.outputs, 0.0f);

        if (!GpuDenseForward(activations[index].data(), rows.size(), layer.inputs,
                             layer.weights.data(), layer.bias.data(), layer.outputs,
                             out.data())) {
            return false;
        }

        if (index + 1 == layers_.size()) {
            for (const Index r : Indices(rows.size())) {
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
                                         const IndexVec& rows,
                                         std::vector<Layer>& gradients, float& loss) const {
    std::vector<FloatVec> activations;
    if (!ForwardBatchOnGpu(features, rows, activations)) {
        return false;
    }

    const Index batch = rows.size();
    const FloatVec& output = activations.back();

    loss = 0.0f;
    FloatVec delta(batch * class_count_, 0.0f);
    for (const Index r : Indices(batch)) {
        const int label = features.labels[rows[r]];
        const float* probabilities = output.data() + r * class_count_;

        if (label >= 0 && AsIndex(label) < class_count_) {
            loss -= std::log(std::max(probabilities[AsIndex(label)], 1e-12f));
        }
        for (const Index k : Indices(class_count_)) {
            delta[r * class_count_ + k] =
                probabilities[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }
    }

    FloatVec previous;
    for (Index index = layers_.size(); index-- > 0;) {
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

        const FloatVec& inputs = activations[index];
        for (const Index i : Indices(previous.size())) {
            previous[i] *= ActivationDerivative(inputs[i], params_.activation);
        }
        delta = previous;
    }

    return true;
}

// зворотне поширення помилки для пакета
float MlpClassifier::LossAndGradient(const FeatureMatrix& features,
                                     const IndexVec& rows,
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

    std::vector<FloatVec> activations;

    for (Index row : rows) {
        const FloatVec output = Forward(features.Row(row), &activations);
        const int label = features.labels[row];

        if (label >= 0 && AsIndex(label) < class_count_) {
            loss -= std::log(std::max(output[AsIndex(label)], 1e-12f));
        }

        FloatVec delta(class_count_, 0.0f);
        for (const Index k : Indices(class_count_)) {
            delta[k] = output[k] - ((static_cast<int>(k) == label) ? 1.0f : 0.0f);
        }

        for (Index index = layers_.size(); index-- > 0;) {
            const Layer& layer = layers_[index];
            Layer& gradient = gradients[index];
            const FloatVec& inputs = activations[index];

            for (const Index o : Indices(layer.outputs)) {
                float* gradient_row = gradient.weights.data() + o * layer.inputs;
                for (const Index i : Indices(layer.inputs)) {
                    gradient_row[i] += delta[o] * inputs[i];
                }
                gradient.bias[o] += delta[o];
            }

            if (index == 0) {
                break;
            }

            FloatVec previous(layer.inputs, 0.0f);
            for (const Index i : Indices(layer.inputs)) {
                float sum = 0.0f;
                for (const Index o : Indices(layer.outputs)) {
                    sum += layer.weights[o * layer.inputs + i] * delta[o];
                }
                previous[i] = sum * ActivationDerivative(inputs[i], params_.activation);
            }
            delta = std::move(previous);
        }
    }

    return FinishGradient(rows.size(), gradients, loss);
}

// усереднення по пакету й додавання L2-складової
float MlpClassifier::FinishGradient(Index batch, std::vector<Layer>& gradients,
                                    float loss) const {
    const float scale = 1.0f / AsFloat(batch);
    loss *= scale;

    for (const Index index : Indices(gradients.size())) {
        for (float& value : gradients[index].weights) {
            value *= scale;
        }
        for (float& value : gradients[index].bias) {
            value *= scale;
        }

        for (const Index i : Indices(layers_[index].weights.size())) {
            loss += 0.5f * params_.l2 * layers_[index].weights[i] * layers_[index].weights[i];
            gradients[index].weights[i] += params_.l2 * layers_[index].weights[i];
        }
    }

    return loss;
}

std::vector<Prediction> MlpClassifier::PredictBatch(const FeatureMatrix& features,
                                                    const IndexVec& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    std::vector<FloatVec> activations;
    if (!ForwardBatchOnGpu(features, rows, activations)) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    const FloatVec& output = activations.back();
    std::vector<Prediction> predictions(rows.size());

    for (const Index r : Indices(rows.size())) {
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

// перемішування, міні-пакети, крок проти градієнта
void MlpClassifier::Fit(const FeatureMatrix& features, const IndexVec& rows,
                        Index class_count, const TrainingContext& context) {
    Build(features.columns, class_count);
    if (rows.empty()) {
        return;
    }

    IndexVec order = rows;
    std::mt19937 rng(params_.seed + 1);

    const int batch_size = std::max(1, params_.batch_size);
    std::vector<Layer> gradients;

    for (const int epoch : Steps(params_.epochs)) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        float epoch_loss = 0.0f;
        int batches = 0;

        for (Index start = 0; start < order.size();
             start += AsIndex(batch_size)) {
            const Index end =
                std::min(start + AsIndex(batch_size), order.size());
            const IndexVec batch(order.begin() + static_cast<long long>(start),
                                                 order.begin() + static_cast<long long>(end));

            epoch_loss += LossAndGradient(features, batch, gradients);
            ++batches;

            for (const Index index : Indices(layers_.size())) {
                for (const Index i : Indices(layers_[index].weights.size())) {
                    layers_[index].weights[i] -=
                        params_.learning_rate * gradients[index].weights[i];
                }
                for (const Index i : Indices(layers_[index].bias.size())) {
                    layers_[index].bias[i] -= params_.learning_rate * gradients[index].bias[i];
                }
            }
        }

        epoch_loss /= AsFloat(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        const std::vector<Prediction> epoch_predictions = PredictBatch(features, rows, 1, context);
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

std::vector<FloatVec> MlpClassifier::Trace(const float* input) const {
    std::vector<FloatVec> activations;
    if (!layers_.empty()) {
        Forward(input, &activations);
    }
    return activations;
}

Prediction MlpClassifier::Predict(const float* features, Index count) const {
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
