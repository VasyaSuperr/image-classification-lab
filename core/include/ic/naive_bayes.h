// Gaussian naive Bayes.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

namespace ic {
// smoothing keeps a variance from being zero
struct NaiveBayesParams {
    float variance_smoothing = 1e-3f;
};

// a mean and a variance per class and feature
class NaiveBayesClassifier : public Classifier {
public:
    explicit NaiveBayesClassifier(const NaiveBayesParams& params = {});

    void SetParams(const NaiveBayesParams& params) { params_ = params; }
    const NaiveBayesParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Naive Bayes"; }
    bool SupportsInstantParameterChange() const override { return true; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;

    const std::vector<float>& Means() const { return means_; }
    const std::vector<float>& Variances() const { return variances_; }
    const std::vector<float>& LogPriors() const { return log_priors_; }

private:
    NaiveBayesParams params_;
    std::vector<float> means_;
    std::vector<float> variances_;
    std::vector<float> log_priors_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

}
