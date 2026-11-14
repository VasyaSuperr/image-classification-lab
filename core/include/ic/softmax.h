// Softmax (multinomial logistic) regression.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

namespace ic {
// the step actually taken is learning_rate / columns
struct SoftmaxParams {
    float learning_rate = 1.0f;
    int epochs = 60;
    int batch_size = 32;
    float l2 = 1e-4f;
    std::uint32_t seed = 1;
};

class SoftmaxClassifier : public Classifier {
public:
    explicit SoftmaxClassifier(const SoftmaxParams& params = {});

    void SetParams(const SoftmaxParams& params) { params_ = params; }
    const SoftmaxParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Softmax regression"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;
    const std::vector<float>& LossHistory() const override { return loss_history_; }

    const std::vector<float>& Weights() const { return weights_; }
    std::size_t Columns() const { return columns_; }
    std::size_t ClassCount() const { return class_count_; }

    void Initialise(std::size_t columns, std::size_t class_count);
    std::vector<float>& MutableWeights() { return weights_; }
    std::vector<float>& MutableBias() { return bias_; }
    const std::vector<float>& Bias() const { return bias_; }
    float LossAndGradient(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                          std::vector<float>& weight_gradient,
                          std::vector<float>& bias_gradient) const;

private:
    void FitScaled(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                   std::size_t class_count, const TrainingContext& context);

    SoftmaxParams params_;
    std::vector<float> weights_;
    std::vector<float> bias_;
    std::vector<float> loss_history_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

// scores -> probabilities
void SoftmaxInPlace(std::vector<float>& logits);

void SoftmaxInPlace(float* logits, std::size_t count);

}
