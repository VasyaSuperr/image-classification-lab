// Gaussian naive Bayes.
#include "ic/naive_bayes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace ic {
namespace {
constexpr float kLogTwoPi = 1.8378771f;

}

NaiveBayesClassifier::NaiveBayesClassifier(const NaiveBayesParams& params) : params_(params) {}

// mean and variance of every feature in every class
void NaiveBayesClassifier::Fit(const FeatureMatrix& features,
                               const std::vector<std::size_t>& rows, std::size_t class_count,
                               const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;

    means_.assign(class_count * columns_, 0.0f);
    variances_.assign(class_count * columns_, 0.0f);
    log_priors_.assign(class_count, 0.0f);

    std::vector<std::size_t> counts(class_count, 0);

    for (std::size_t row : rows) {
        const int label = features.labels[row];
        if (label < 0 || static_cast<std::size_t>(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        float* target = means_.data() + static_cast<std::size_t>(label) * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            target[c] += source[c];
        }
        ++counts[static_cast<std::size_t>(label)];
    }

    for (std::size_t label = 0; label < class_count; ++label) {
        if (counts[label] == 0) {
            continue;
        }
        float* target = means_.data() + label * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            target[c] /= static_cast<float>(counts[label]);
        }
    }

    for (std::size_t row : rows) {
        const int label = features.labels[row];
        if (label < 0 || static_cast<std::size_t>(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        const float* mean = means_.data() + static_cast<std::size_t>(label) * columns_;
        float* variance = variances_.data() + static_cast<std::size_t>(label) * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            const float diff = source[c] - mean[c];
            variance[c] += diff * diff;
        }
    }

    for (std::size_t label = 0; label < class_count; ++label) {
        float* variance = variances_.data() + label * columns_;
        const float divisor = counts[label] > 0 ? static_cast<float>(counts[label]) : 1.0f;
        for (std::size_t c = 0; c < columns_; ++c) {
            variance[c] = variance[c] / divisor + params_.variance_smoothing;
        }

        log_priors_[label] = counts[label] > 0
                                 ? std::log(static_cast<float>(counts[label]) /
                                            static_cast<float>(rows.size()))
                                 : -std::numeric_limits<float>::infinity();
    }

    context.Report(1.0f);
}

// log prior + sum of log likelihoods; the largest wins
Prediction NaiveBayesClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (means_.empty() || count != columns_) {
        return prediction;
    }

    float best = -std::numeric_limits<float>::infinity();

    for (std::size_t label = 0; label < class_count_; ++label) {
        const float* mean = means_.data() + label * columns_;
        const float* variance = variances_.data() + label * columns_;

        float log_likelihood = log_priors_[label];
        for (std::size_t c = 0; c < columns_; ++c) {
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
