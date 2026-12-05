// Softmax regression.
#include "ic/softmax.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include "common_types.h"

namespace ic {
// віднімаємо максимум, щоб exp() не переповнився
void SoftmaxInPlace(float* logits, Index count) {
    if (logits == nullptr || count == 0) {
        return;
    }

    const float largest = *std::max_element(logits, logits + count);
    float sum = 0.0f;
    for (const Index i : Indices(count)) {
        logits[i] = std::exp(logits[i] - largest);
        sum += logits[i];
    }
    if (sum <= 0.0f) {
        return;
    }
    for (const Index i : Indices(count)) {
        logits[i] /= sum;
    }
}

void SoftmaxInPlace(std::vector<float>& logits) {
    SoftmaxInPlace(logits.data(), logits.size());
}

SoftmaxClassifier::SoftmaxClassifier(const SoftmaxParams& params) : params_(params) {}

void SoftmaxClassifier::Initialise(Index columns, Index class_count) {
    columns_ = columns;
    class_count_ = class_count;
    weights_.assign(class_count * columns, 0.0f);
    bias_.assign(class_count, 0.0f);
    loss_history_.clear();
}

// перехресна ентропія з L2-регуляризацією та її градієнт
float SoftmaxClassifier::LossAndGradient(const FeatureMatrix& features,
                                         const IndexVec& rows,
                                         FloatVec& weight_gradient,
                                         FloatVec& bias_gradient) const {
    weight_gradient.assign(weights_.size(), 0.0f);
    bias_gradient.assign(bias_.size(), 0.0f);

    if (rows.empty()) {
        return 0.0f;
    }

    float loss = 0.0f;
    FloatVec probabilities(class_count_, 0.0f);

    for (Index row : rows) {
        const float* input = features.Row(row);
        const int label = features.labels[row];

        for (const Index k : Indices(class_count_)) {
            float sum = bias_[k];
            const float* weight_row = weights_.data() + k * columns_;
            for (const Index c : Indices(columns_)) {
                sum += weight_row[c] * input[c];
            }
            probabilities[k] = sum;
        }
        SoftmaxInPlace(probabilities);

        if (label >= 0 && AsIndex(label) < class_count_) {
            loss -= std::log(std::max(probabilities[AsIndex(label)], 1e-12f));
        }

        for (const Index k : Indices(class_count_)) {
            const float target = (static_cast<int>(k) == label) ? 1.0f : 0.0f;
            const float delta = probabilities[k] - target;

            float* gradient_row = weight_gradient.data() + k * columns_;
            for (const Index c : Indices(columns_)) {
                gradient_row[c] += delta * input[c];
            }
            bias_gradient[k] += delta;
        }
    }

    const float scale = 1.0f / AsFloat(rows.size());
    for (float& value : weight_gradient) {
        value *= scale;
    }
    for (float& value : bias_gradient) {
        value *= scale;
    }
    loss *= scale;

    for (const Index i : Indices(weights_.size())) {
        loss += 0.5f * params_.l2 * weights_[i] * weights_[i];
        weight_gradient[i] += params_.l2 * weights_[i];
    }

    return loss;
}

// стандартизація, навчання, перенесення масштабу у ваги
void SoftmaxClassifier::Fit(const FeatureMatrix& features,
                            const IndexVec& rows, Index class_count,
                            const TrainingContext& context) {
    Standardisation standardisation;
    const FeatureMatrix scaled = StandardiseRows(features, rows, standardisation);
    IndexVec local(scaled.rows);
    std::iota(local.begin(), local.end(), 0);

    FitScaled(scaled, local, class_count, context);
    FoldStandardisation(standardisation, weights_, bias_, class_count_, columns_);
}

// градієнтний спуск міні-пакетами
void SoftmaxClassifier::FitScaled(const FeatureMatrix& features,
                                  const IndexVec& rows, Index class_count,
                                  const TrainingContext& context) {
    Initialise(features.columns, class_count);
    if (rows.empty()) {
        return;
    }

    IndexVec order = rows;
    std::mt19937 rng(params_.seed);

    const int batch_size = std::max(1, params_.batch_size);
    FloatVec weight_gradient;
    FloatVec bias_gradient;
    const float step =
        params_.learning_rate / AsFloat(std::max<Index>(features.columns, 1));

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

            epoch_loss += LossAndGradient(features, batch, weight_gradient, bias_gradient);
            ++batches;

            for (const Index i : Indices(weights_.size())) {
                weights_[i] -= step * weight_gradient[i];
            }
            for (const Index i : Indices(bias_.size())) {
                bias_[i] -= step * bias_gradient[i];
            }
        }

        epoch_loss /= AsFloat(std::max(1, batches));
        loss_history_.push_back(epoch_loss);

        Index correct = 0;
        for (Index row : rows) {
            if (Predict(features.Row(row), columns_).label == features.labels[row]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = epoch_loss;
        update.train_accuracy =
            AsFloat(correct) / AsFloat(rows.size());
        context.ReportEpoch(update);
        context.Report(AsFloat(epoch + 1) / AsFloat(params_.epochs));
    }
}

Prediction SoftmaxClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (weights_.empty() || count != columns_) {
        return prediction;
    }

    for (const Index k : Indices(class_count_)) {
        float sum = bias_[k];
        const float* weight_row = weights_.data() + k * columns_;
        for (const Index c : Indices(columns_)) {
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
