// Linear SVM.
#include "ic/svm.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include "common_types.h"

namespace ic {
namespace {
constexpr float kMargin = 1.0f;

}

SvmClassifier::SvmClassifier(const SvmParams& params) : params_(params) {}

// сума max(0, хибний - правильний + 1) по хибних класах
float SvmClassifier::HingeLoss(const FeatureMatrix& features,
                               const IndexVec& rows) const {
    if (rows.empty()) {
        return 0.0f;
    }

    float total = 0.0f;
    FloatVec scores(class_count_, 0.0f);

    for (Index row : rows) {
        const float* input = features.Row(row);
        const int label = features.labels[row];
        if (label < 0 || AsIndex(label) >= class_count_) {
            continue;
        }

        for (const Index k : Indices(class_count_)) {
            float sum = bias_[k];
            const float* weight_row = weights_.data() + k * columns_;
            for (const Index c : Indices(columns_)) {
                sum += weight_row[c] * input[c];
            }
            scores[k] = sum;
        }

        const float correct = scores[AsIndex(label)];
        for (const Index k : Indices(class_count_)) {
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
        1.0f / (std::max(params_.c, 1e-6f) * AsFloat(rows.size()));
    return total / AsFloat(rows.size()) + 0.5f * lambda * regulariser;
}

void SvmClassifier::Fit(const FeatureMatrix& features, const IndexVec& rows,
                        Index class_count, const TrainingContext& context) {
    Standardisation standardisation;
    const FeatureMatrix scaled = StandardiseRows(features, rows, standardisation);
    IndexVec local(scaled.rows);
    std::iota(local.begin(), local.end(), 0);

    FitScaled(scaled, local, class_count, context);
    FoldStandardisation(standardisation, weights_, bias_, class_count_, columns_);
}

// ваги змінюють лише класи, що потрапили в межу зазору
void SvmClassifier::FitScaled(const FeatureMatrix& features, const IndexVec& rows,
                              Index class_count, const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    weights_.assign(class_count * columns_, 0.0f);
    bias_.assign(class_count, 0.0f);
    loss_history_.clear();

    if (rows.empty()) {
        return;
    }

    IndexVec order = rows;
    std::mt19937 rng(params_.seed);

    const int batch_size = std::max(1, params_.batch_size);
    const float regularisation =
        1.0f / (std::max(params_.c, 1e-6f) * AsFloat(rows.size()));
    const float step =
        params_.learning_rate / AsFloat(std::max<Index>(columns_, 1));

    FloatVec scores(class_count_, 0.0f);
    FloatVec weight_gradient(weights_.size(), 0.0f);
    FloatVec bias_gradient(bias_.size(), 0.0f);

    for (const int epoch : Steps(params_.epochs)) {
        if (context.Cancelled()) {
            break;
        }

        std::shuffle(order.begin(), order.end(), rng);

        for (Index start = 0; start < order.size();
             start += AsIndex(batch_size)) {
            const Index end =
                std::min(start + AsIndex(batch_size), order.size());

            std::fill(weight_gradient.begin(), weight_gradient.end(), 0.0f);
            std::fill(bias_gradient.begin(), bias_gradient.end(), 0.0f);

            for (Index i = start; i < end; ++i) {
                const Index row = order[i];
                const float* input = features.Row(row);
                const int label = features.labels[row];
                if (label < 0 || AsIndex(label) >= class_count_) {
                    continue;
                }

                for (const Index k : Indices(class_count_)) {
                    float sum = bias_[k];
                    const float* weight_row = weights_.data() + k * columns_;
                    for (const Index c : Indices(columns_)) {
                        sum += weight_row[c] * input[c];
                    }
                    scores[k] = sum;
                }

                const Index correct_index = AsIndex(label);
                const float correct = scores[correct_index];

                for (const Index k : Indices(class_count_)) {
                    if (k == correct_index) {
                        continue;
                    }
                    if (scores[k] - correct + kMargin <= 0.0f) {
                        continue;
                    }

                    float* wrong_gradient = weight_gradient.data() + k * columns_;
                    float* correct_gradient = weight_gradient.data() + correct_index * columns_;
                    for (const Index c : Indices(columns_)) {
                        wrong_gradient[c] += input[c];
                        correct_gradient[c] -= input[c];
                    }
                    bias_gradient[k] += 1.0f;
                    bias_gradient[correct_index] -= 1.0f;
                }
            }

            const float scale = 1.0f / AsFloat(end - start);
            for (const Index i : Indices(weights_.size())) {
                const float gradient = weight_gradient[i] * scale + regularisation * weights_[i];
                weights_[i] -= step * gradient;
            }
            for (const Index i : Indices(bias_.size())) {
                bias_[i] -= step * bias_gradient[i] * scale;
            }
        }

        const float loss = HingeLoss(features, rows);
        loss_history_.push_back(loss);

        Index correct = 0;
        for (Index row : rows) {
            if (Predict(features.Row(row), columns_).label == features.labels[row]) {
                ++correct;
            }
        }

        EpochUpdate update;
        update.epoch = epoch + 1;
        update.total_epochs = params_.epochs;
        update.loss = loss;
        update.train_accuracy = AsFloat(correct) / AsFloat(rows.size());
        context.ReportEpoch(update);
        context.Report(AsFloat(epoch + 1) / AsFloat(params_.epochs));
    }
}

Prediction SvmClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (weights_.empty() || count != columns_) {
        return prediction;
    }

    float best = -std::numeric_limits<float>::max();
    for (const Index k : Indices(class_count_)) {
        float sum = bias_[k];
        const float* weight_row = weights_.data() + k * columns_;
        for (const Index c : Indices(columns_)) {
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
