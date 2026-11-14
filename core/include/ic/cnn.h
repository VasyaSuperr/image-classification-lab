// Convolutional network: two conv + pool blocks, a hidden layer, softmax.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

namespace ic {
// defaults chosen on a validation split of CIFAR-10
struct CnnParams {
    int filters_first = 16;
    int filters_second = 32;
    int kernel = 3;
    int hidden = 128;
    float learning_rate = 0.001f;
    float momentum = 0.9f;
    int epochs = 15;
    int batch_size = 16;
    float l2 = 0.0f;
    std::uint32_t seed = 1;

    int input_size = 32;
    int input_channels = 3;
};

// RGBRGB... -> all R, all G, all B
void InterleavedToPlanar(const float* interleaved, int channels, int size, float* planar);

class CnnClassifier : public Classifier {
public:
    explicit CnnClassifier(const CnnParams& params = {});

    void SetParams(const CnnParams& params) { params_ = params; }
    const CnnParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::vector<Prediction> PredictBatch(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         int thread_count,
                                         const TrainingContext& context) const override;
    std::string Name() const override { return "CNN"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;
    const std::vector<float>& LossHistory() const override { return loss_history_; }

    struct ConvLayer {
        std::vector<float> weights;
        std::vector<float> bias;
        int filters = 0;
        int in_channels = 0;
        int kernel = 0;
    };

    struct DenseLayer {
        std::vector<float> weights;
        std::vector<float> bias;
        std::size_t inputs = 0;
        std::size_t outputs = 0;
    };

    struct Gradients {
        ConvLayer first;
        ConvLayer second;
        DenseLayer hidden;
        DenseLayer dense;
    };

    struct Trace {
        int size = 0;
        int half = 0;
        int quarter = 0;
        std::vector<float> input;
        std::vector<float> conv_first;
        std::vector<float> pool_first;
        std::vector<float> conv_second;
        std::vector<float> pool_second;
        std::vector<float> hidden;
        std::vector<float> output;
    };
    Trace TraceForward(const float* input) const;

    const ConvLayer& First() const { return first_; }
    const ConvLayer& Second() const { return second_; }
    const DenseLayer& Hidden() const { return hidden_; }
    const DenseLayer& Dense() const { return dense_; }

    void Build(std::size_t class_count);
    float LossAndGradient(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                          Gradients& gradients) const;

    ConvLayer& MutableFirst() { return first_; }
    ConvLayer& MutableSecond() { return second_; }
    DenseLayer& MutableHidden() { return hidden_; }
    DenseLayer& MutableDense() { return dense_; }

private:
    struct Activations;
    struct BatchActivations;

    std::vector<float> Forward(const float* input, Activations* activations) const;

    bool ForwardBatchOnGpu(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                           BatchActivations& state) const;

    bool LossAndGradientOnGpu(const FeatureMatrix& features,
                              const std::vector<std::size_t>& rows, Gradients& gradients,
                              float& loss) const;

    float FinishGradient(std::size_t batch, Gradients& gradients, float loss) const;

    bool HasHidden() const { return !hidden_.weights.empty(); }

    CnnParams params_;
    ConvLayer first_;
    ConvLayer second_;
    DenseLayer hidden_;
    DenseLayer dense_;
    std::vector<float> loss_history_;
    std::size_t class_count_ = 0;

    int first_size_ = 0;
    int second_size_ = 0;
};

}
