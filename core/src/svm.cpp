// Linear SVM.
#include "ic/svm.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace ic {
namespace {
constexpr float kMargin = 1.0f;

}

SvmClassifier::SvmClassifier(const SvmParams& params) : params_(params) {}

// sum of max(0, wrong - right + 1) over the wrong classes
float SvmClassifier::HingeLoss(const FeatureMatrix& features,
                               const std::vector<std::size_t>& rows) const {
    if (rows.empty()) {
        return 0.0f;
    }

    float total = 0.0f;
    std::vector<float> scores(class_count_, 0.0f);

    for (std::size_t row : rows) {
        const float* input = features.Row(row);
        const int label = features.labels[row];
        if (label < 0 || static_cast<std::size_t>(label) >= class_count_) {
            continue;
        }

        for (std::size_t k = 0; k < class_count_; ++k) {
            float sum = bias_[k];
            const float* weight_row = weights_.data() + k * columns_;
            for (std::size_t c = 0; c < columns_; ++c) {
                sum += weight_row[c] * input[c];
            }
            scores[k] = sum;
        }

        const float correct = scores[static_cast<std::size_t>(label)];
        for (std::size_t k = 0; k < class_count_; ++k) {
            if (static_cast<int>(k) == label) {
                continue;
            }
            total += std::max(0.0f, scores[k] - correct + kMargin);
        }
    }

    float regulariser = 0.0f;
    for (float weight : weights_) {
        regulariser += weight * weight;
    }

    const float lambda =
        1.0f / (std::max(params_.c, 1e-6f) * static_cast<float>(rows.size()));
    return total / static_cast<float>(rows.size()) + 0.5f * lambda * regulariser;
}

void SvmClassifier::Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                        std::size_t class_count, const TrainingContext& context) {
    Standardisation standardisation;
    const FeatureMatrix scaled = StandardiseRows(features, rows, standardisation);
    std::vector<std::size_t> local(scaled.rows);
    std::iota(local.begin(), local.end(), 0);

    FitScaled(scaled, local, class_count, context);
    FoldStandardisation(standardisation, weights_, bias_, class_count_, columns_);
}

// only classes inside the margin move the weights
void SvmClassifier::FitScaled(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                              std::size_t class_count, const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    weights_.assign(class_count * columns_, 0.0f);
    bias_.assign(class_count, 0.0f);
    loss_history_.clear();

    if (rows.empty()) {
        return;
    }

    std::vector<std::size_t> order = rows;
    std::mt19937 rng(params_.seed);

    const int batch_size = std::max(1, params_.batch_size);
    const float regularisation =
        1.0f / (std::max(params_.c, 1e-6f) * static_cast<float>(rows.size()));
    const float step =
        params_.learning_rate / static_cast<float>(std::max<std::size_t>(columns_, 1));

    std::vector<float> scores(class_count_, 0.0f);
    std::vector<float> weight_gradient(weights_.size(), 0.0f);
    std::vector<float> bias_gradient(bias_.size(), 0.0f);

    for (int epoch = 0; epoch < params_.epochs; ++epoch) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(batch_size)) {
            const std::size_t end =
                std::min(start + static_cast<std::size_t>(batch_size), order.size());

            std::fill(weight_gradient.begin(), weight_gradient.end(), 0.0f);
            std::fill(bias_gradient.begin(), bias_gradient.end(), 0.0f);

            for (std::size_t i = start; i < end; ++i) {
                const std::size_t row = order[i];
                const float* input = features.Row(row);
                const int label = features.labels[row];
                if (label < 0 || static_cast<std::size_t>(label) >= class_count_) {
                    continue;
                }

                for (std::size_t k = 0; k < class_count_; ++k) {
                    float sum = bias_[k];
                    const float* weight_row = weights_.data() + k * columns_;
                    for (std::size_t c = 0; c < columns_; ++c) {
                        sum += weight_row[c] * input[c];
                    }
                    scores[k] = sum;
                }

                const std::size_t correct_index = static_cast<std::size_t>(label);
                const float correct = scores[correct_index];

                for (std::size_t k = 0; k < class_count_; ++k) {
                    if (k == correct_index) {
                        continue;
                    }
                    if (scores[k] - correct + kMargin <= 0.0f) {
                        continue;
                    }

                    float* wrong_gradient = weight_gradient.data() + k * columns_;
                    float* correct_gradient = weight_gradient.data() + correct_index * columns_;
                    for (std::size_t c = 0; c < columns_; ++c) {
                        wrong_gradient[c] += input[c];
                        correct_gradient[c] -= input[c];
                    }
                    bias_gradient[k] += 1.0f;
                    bias_gradient[correct_index] -= 1.0f;
                }
            }

            const float scale = 1.0f / static_cast<float>(end - start);
            for (std::size_t i = 0; i < weights_.size(); ++i) {
                const float gradient = weight_gradient[i] * scale + regularisation * weights_[i];
                weights_[i] -= step * gradient;
            }
            for (std::size_t i = 0; i < bias_.size(); ++i) {
                bias_[i] -= step * bias_gradient[i] * scale;
            }
        }

        const float loss = HingeLoss(features, rows);
        loss_history_.push_back(loss);

        std::size_t correct = 0;
        for (std::size_t row : rows) {
            if (Predict(features.Row(row), columns_).label == features.labels[row]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = loss;
        update.train_accuracy = static_cast<float>(correct) / static_cast<float>(rows.size());
        context.ReportEpoch(update);
        context.Report(static_cast<float>(epoch + 1) / static_cast<float>(params_.epochs));
    }
}

Prediction SvmClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (weights_.empty() || count != columns_) {
        return prediction;
    }

    float best = -std::numeric_limits<float>::max();
    for (std::size_t k = 0; k < class_count_; ++k) {
        float sum = bias_[k];
        const float* weight_row = weights_.data() + k * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            sum += weight_row[c] * features[c];
        }
        prediction.scores[k] = sum;
        if (sum > best) {
            best = sum;
            prediction.label = static_cast<int>(k);
        }
    }

    return prediction;
}

std::size_t SvmClassifier::ModelSizeBytes() const {
    return (weights_.size() + bias_.size()) * sizeof(float);
}

}
