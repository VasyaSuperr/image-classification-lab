// Linear SVM trained by sub-gradient descent.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

namespace ic {
// needs many epochs: 300 by default
struct SvmParams {
    float c = 1.0f;
    float learning_rate = 0.03f;
    int epochs = 300;
    int batch_size = 32;
    std::uint32_t seed = 1;
};

// multi-class hinge loss, one weight vector per class
class SvmClassifier : public Classifier {
public:
    explicit SvmClassifier(const SvmParams& params = {});

    void SetParams(const SvmParams& params) { params_ = params; }
    const SvmParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Linear SVM"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;
    const std::vector<float>& LossHistory() const override { return loss_history_; }

    const std::vector<float>& Weights() const { return weights_; }
    std::size_t Columns() const { return columns_; }
    const std::vector<float>& Bias() const { return bias_; }

private:
    float HingeLoss(const FeatureMatrix& features, const std::vector<std::size_t>& rows) const;

    void FitScaled(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                   std::size_t class_count, const TrainingContext& context);

    SvmParams params_;
    std::vector<float> weights_;
    std::vector<float> bias_;
    std::vector<float> loss_history_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

}
