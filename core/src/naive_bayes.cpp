// Gaussian naive Bayes.
#include "ic/naive_bayes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include "common_types.h"

namespace ic {
namespace {
constexpr float kLogTwoPi = 1.8378771f;

}

NaiveBayesClassifier::NaiveBayesClassifier(const NaiveBayesParams& params) : params_(params) {}

// середнє й дисперсія кожної ознаки в межах класу
void NaiveBayesClassifier::Fit(const FeatureMatrix& features,
                               const IndexVec& rows, Index class_count,
                               const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;

    means_.assign(class_count * columns_, 0.0f);
    variances_.assign(class_count * columns_, 0.0f);
    log_priors_.assign(class_count, 0.0f);

    IndexVec counts(class_count, 0);

    for (Index row : rows) {
        const int label = features.labels[row];
        if (label < 0 || AsIndex(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        float* target = means_.data() + AsIndex(label) * columns_;
        for (const Index c : Indices(columns_)) {
            target[c] += source[c];
        }
        ++counts[AsIndex(label)];
    }

    for (const Index label : Indices(class_count)) {
        if (counts[label] == 0) {
            continue;
        }
        float* target = means_.data() + label * columns_;
        for (const Index c : Indices(columns_)) {
            target[c] /= AsFloat(counts[label]);
        }
    }

    for (Index row : rows) {
        const int label = features.labels[row];
        if (label < 0 || AsIndex(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        const float* mean = means_.data() + AsIndex(label) * columns_;
        float* variance = variances_.data() + AsIndex(label) * columns_;
        for (const Index c : Indices(columns_)) {
            const float diff = source[c] - mean[c];
            variance[c] += diff * diff;
        }
    }

    for (const Index label : Indices(class_count)) {
        float* variance = variances_.data() + label * columns_;
        const float divisor = counts[label] > 0 ? AsFloat(counts[label]) : 1.0f;
        for (const Index c : Indices(columns_)) {
            variance[c] = variance[c] / divisor + params_.variance_smoothing;
        }

        log_priors_[label] = counts[label] > 0
                                 ? std::log(AsFloat(counts[label]) /
                                            AsFloat(rows.size()))
                                 : -std::numeric_limits<float>::infinity();
    }

    context.Report(1.0f);
}

// логарифм апріорної ймовірності плюс сума логарифмів правдоподібностей; обираємо максимум
Prediction NaiveBayesClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (means_.empty() || count != columns_) {
        return prediction;
    }

    float best = -std::numeric_limits<float>::infinity();

    for (const Index label : Indices(class_count_)) {
        const float* mean = means_.data() + label * columns_;
        const float* variance = variances_.data() + label * columns_;

        float log_likelihood = log_priors_[label];
        for (const Index c : Indices(columns_)) {
            const float diff = features[c] - mean[c];
            log_likelihood -=
                0.5f * (kLogTwoPi + std::log(variance[c]) + diff * diff / variance[c]);
        }

        prediction.scores[label] = log_likelihood;
        if (log_likelihood > best) {
            best = log_likelihood;
            prediction.label = static_cast<int>(label);
        }
    }

    return prediction;
}

std::size_t NaiveBayesClassifier::ModelSizeBytes() const {
    return (means_.size() + variances_.size() + log_priors_.size()) * sizeof(float);
}

}
