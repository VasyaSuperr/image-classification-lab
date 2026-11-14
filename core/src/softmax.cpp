// Softmax regression.
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace ic {
// subtract the maximum first so exp() cannot overflow
void SoftmaxInPlace(float* logits, std::size_t count) {
    if (logits == nullptr || count == 0) {
        return;
    }

    const float largest = *std::max_element(logits, logits + count);
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        logits[i] = std::exp(logits[i] - largest);
        sum += logits[i];
    }
    if (sum <= 0.0f) {
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        logits[i] /= sum;
    }
}

void SoftmaxInPlace(std::vector<float>& logits) {
    SoftmaxInPlace(logits.data(), logits.size());
}

SoftmaxClassifier::SoftmaxClassifier(const SoftmaxParams& params) : params_(params) {}

void SoftmaxClassifier::Initialise(std::size_t columns, std::size_t class_count) {
    columns_ = columns;
    class_count_ = class_count;
    weights_.assign(class_count * columns, 0.0f);
    bias_.assign(class_count, 0.0f);
    loss_history_.clear();
}

// cross-entropy with L2 and its gradient
float SoftmaxClassifier::LossAndGradient(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         std::vector<float>& weight_gradient,
                                         std::vector<float>& bias_gradient) const {
    weight_gradient.assign(weights_.size(), 0.0f);
    bias_gradient.assign(bias_.size(), 0.0f);

    if (rows.empty()) {
        return 0.0f;
    }

    float loss = 0.0f;
    std::vector<float> probabilities(class_count_, 0.0f);

    for (std::size_t row : rows) {
        const float* input = features.Row(row);
        const int label = features.labels[row];

        for (std::size_t k = 0; k < class_count_; ++k) {
            float sum = bias_[k];
            const float* weight_row = weights_.data() + k * columns_;
            for (std::size_t c = 0; c < columns_; ++c) {
                sum += weight_row[c] * input[c];
            }
            probabilities[k] = sum;
        }
        SoftmaxInPlace(probabilities);

        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            loss -= std::log(std::max(probabilities[static_cast<std::size_t>(label)], 1e-12f));
        }

        for (std::size_t k = 0; k < class_count_; ++k) {
            const float target = (static_cast<int>(k) == label) ? 1.0f : 0.0f;
            const float delta = probabilities[k] - target;

            float* gradient_row = weight_gradient.data() + k * columns_;
            for (std::size_t c = 0; c < columns_; ++c) {
                gradient_row[c] += delta * input[c];
            }
            bias_gradient[k] += delta;
        }
    }

    const float scale = 1.0f / static_cast<float>(rows.size());
    for (float& value : weight_gradient) {
        value *= scale;
    }
    for (float& value : bias_gradient) {
        value *= scale;
    }
    loss *= scale;

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        loss += 0.5f * params_.l2 * weights_[i] * weights_[i];
        weight_gradient[i] += params_.l2 * weights_[i];
    }

    return loss;
}

// standardise, train, fold the scaling into the weights
void SoftmaxClassifier::Fit(const FeatureMatrix& features,
                            const std::vector<std::size_t>& rows, std::size_t class_count,
                            const TrainingContext& context) {
    Standardisation standardisation;
    const FeatureMatrix scaled = StandardiseRows(features, rows, standardisation);
    std::vector<std::size_t> local(scaled.rows);
    std::iota(local.begin(), local.end(), 0);

    FitScaled(scaled, local, class_count, context);
    FoldStandardisation(standardisation, weights_, bias_, class_count_, columns_);
}

// mini-batch gradient descent
void SoftmaxClassifier::FitScaled(const FeatureMatrix& features,
                                  const std::vector<std::size_t>& rows, std::size_t class_count,
                                  const TrainingContext& context) {
    Initialise(features.columns, class_count);
    if (rows.empty()) {
        return;
    }

    std::vector<std::size_t> order = rows;
    std::mt19937 rng(params_.seed);

    const int batch_size = std::max(1, params_.batch_size);
    std::vector<float> weight_gradient;
    std::vector<float> bias_gradient;
    const float step =
        params_.learning_rate / static_cast<float>(std::max<std::size_t>(features.columns, 1));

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

            epoch_loss += LossAndGradient(features, batch, weight_gradient, bias_gradient);
            ++batches;

            for (std::size_t i = 0; i < weights_.size(); ++i) {
                weights_[i] -= step * weight_gradient[i];
            }
            for (std::size_t i = 0; i < bias_.size(); ++i) {
                bias_[i] -= step * bias_gradient[i];
            }
        }

        epoch_loss /= static_cast<float>(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        std::size_t correct = 0;
        for (std::size_t row : rows) {
            if (Predict(features.Row(row), columns_).label == features.labels[row]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = epoch_loss;
        update.train_accuracy =
            static_cast<float>(correct) / static_cast<float>(rows.size());
        context.ReportEpoch(update);
        context.Report(static_cast<float>(epoch + 1) / static_cast<float>(params_.epochs));
    }
}

Prediction SoftmaxClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (weights_.empty() || count != columns_) {
        return prediction;
    }

    for (std::size_t k = 0; k < class_count_; ++k) {
        float sum = bias_[k];
        const float* weight_row = weights_.data() + k * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            sum += weight_row[c] * features[c];
        }
        prediction.scores[k] = sum;
    }

    SoftmaxInPlace(prediction.scores);
    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

std::size_t SoftmaxClassifier::ModelSizeBytes() const {
    return (weights_.size() + bias_.size()) * sizeof(float);
}

}
