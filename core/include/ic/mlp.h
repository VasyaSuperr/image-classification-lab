// Multilayer perceptron trained by backpropagation.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

namespace ic {
enum class Activation {
    kRelu,
    kTanh,
};

const char* ActivationName(Activation activation);

struct MlpParams {
    std::vector<int> hidden_layers = {64};
    Activation activation = Activation::kRelu;
    float learning_rate = 0.05f;
    int epochs = 60;
    int batch_size = 32;
    float l2 = 1e-4f;
    std::uint32_t seed = 1;
};

class MlpClassifier : public Classifier {
public:
    explicit MlpClassifier(const MlpParams& params = {});

    void SetParams(const MlpParams& params) { params_ = params; }
    const MlpParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::vector<Prediction> PredictBatch(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         int thread_count,
                                         const TrainingContext& context) const override;
    std::string Name() const override { return "MLP"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;
    const std::vector<float>& LossHistory() const override { return loss_history_; }

    struct Layer {
        std::vector<float> weights;
        std::vector<float> bias;
        std::size_t inputs = 0;
        std::size_t outputs = 0;
    };

    const std::vector<Layer>& Layers() const { return layers_; }

    // output of every layer for one input
    std::vector<std::vector<float>> Trace(const float* input) const;
    std::vector<Layer>& MutableLayers() { return layers_; }

    void Build(std::size_t columns, std::size_t class_count);
    // public so the tests can check the gradient numerically
    float LossAndGradient(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                          std::vector<Layer>& gradients) const;

private:
    std::vector<float> Forward(const float* input,
                               std::vector<std::vector<float>>* activations) const;

    bool ForwardBatchOnGpu(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                           std::vector<std::vector<float>>& activations) const;

    bool LossAndGradientOnGpu(const FeatureMatrix& features,
                              const std::vector<std::size_t>& rows,
                              std::vector<Layer>& gradients, float& loss) const;

    float FinishGradient(std::size_t batch, std::vector<Layer>& gradients, float loss) const;

    MlpParams params_;
    std::vector<Layer> layers_;
    std::vector<float> loss_history_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

}
