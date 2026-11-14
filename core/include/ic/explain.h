// Intermediate values behind a decision, for the step-by-step view.
#pragma once

#include "ic/classifier.h"
#include "ic/dataset.h"
#include "ic/features.h"
#include "ic/image.h"
#include "ic/naive_bayes.h"
#include "ic/pca.h"
#include "ic/reference.h"
#include "ic/tree.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ic {
std::optional<FeatureKind> KindOfExtractor(const FeatureExtractor& extractor);

// edge strength at every pixel
Image GradientMagnitude(const Image& image);

// HOG histograms before block normalisation
struct HogCells {
    int cells_x = 0;
    int cells_y = 0;
    std::vector<float> histograms;

    float At(int x, int y, int bin) const {
        return histograms[(static_cast<std::size_t>(y) * cells_x + x) * kHogBins +
                          static_cast<std::size_t>(bin)];
    }
};
HogCells ComputeHogCells(const Image& prepared, int size);

// the image put back together from its coefficients
Image PcaReconstruct(const PcaExtractor& pca, const std::vector<float>& coefficients, int size,
                     int channels);

Image PcaComponentImage(const PcaExtractor& pca, int component, int size, int channels);

std::vector<float> HogFeaturesPerCell(const std::vector<float>& features, int size);

// what feature number i measures, in words
std::string DescribeFeature(FeatureKind kind, std::size_t index, const PreprocessSpec& spec,
                            Language language = Language::kEnglish);

struct PixelBox {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};
// where on the image that feature looks
std::optional<PixelBox> FeatureLocation(FeatureKind kind, std::size_t index,
                                        const PreprocessSpec& spec);

struct Neighbour {
    std::size_t stored = 0;
    float distance = 0.0f;
    int label = 0;
};
// the k nearest training rows with distances
std::vector<Neighbour> KnnNeighbours(const KnnClassifier& knn, const std::vector<float>& features);

// what one feature adds to a class score
float NaiveBayesTerm(const NaiveBayesClassifier& model, std::size_t label, std::size_t feature,
                     float value);

std::vector<float> NaiveBayesEvidence(const NaiveBayesClassifier& model,
                                      const std::vector<float>& features, std::size_t for_class,
                                      std::size_t against);

// weight x feature for one class
std::vector<float> LinearContributions(const Classifier& model, const std::vector<float>& features,
                                       std::size_t class_index);

struct TreeStep {
    int node = 0;
    int feature = -1;
    float threshold = 0.0f;
    float value = 0.0f;
    bool went_left = false;
};
// the questions asked on the way to a leaf
std::vector<TreeStep> TreePath(const DecisionTreeClassifier& tree, const std::vector<float>& features);

// the class each tree chose
std::vector<int> ForestVotes(const RandomForestClassifier& forest, const std::vector<float>& features);

Image RawFeaturesToImage(const float* features, int size, int channels);

Image PlaneToImage(const float* plane, int size);

Image FilterToImage(const float* weights, int in_channels, int kernel);

struct LayerStep {
    std::string name;
    std::size_t parameters = 0;
    float weight_size = 0.0f;
    float gradient_size = 0.0f;
};

// one training step on one image, layer by layer
struct BackpropStep {
    int target = 0;
    float learning_rate = 0.0f;
    float loss_before = 0.0f;
    float loss_after = 0.0f;
    std::vector<float> before;
    std::vector<float> after;
    std::vector<float> output_error;
    std::vector<LayerStep> layers;
    std::vector<float> first_filter_gradient;
    int filters = 0;
    int kernel = 0;
    int in_channels = 0;
};

// trains a copy of the model so the real one stays as it is
class SingleImageTrainer {
public:
    virtual ~SingleImageTrainer() = default;

    static std::unique_ptr<SingleImageTrainer> Create(const Classifier& model);

    virtual BackpropStep Step(const std::vector<float>& features, int target,
                              float rate_scale = 1.0f) = 0;
    virtual const Classifier& Model() const = 0;

    int Steps() const { return steps_; }

protected:
    int steps_ = 0;
};

}
