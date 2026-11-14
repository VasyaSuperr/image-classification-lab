// Values shown by the step-by-step explanation.
#include "ic/explain.h"

#include "ic/cnn.h"
#include "ic/mlp.h"
#include "ic/preprocess.h"
#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/visualise.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ic {
std::optional<FeatureKind> KindOfExtractor(const FeatureExtractor& extractor) {
    const std::string name = extractor.Name();
    for (FeatureKind kind : kAllFeatureKinds) {
        if (name == FeatureKindName(kind)) {
            return kind;
        }
    }
    return std::nullopt;
}

Image GradientMagnitude(const Image& image) {
    const Image grey = ToGrayscale(image);
    Image result;
    result.width = grey.width;
    result.height = grey.height;
    result.channels = 1;
    result.pixels.assign(grey.pixels.size(), 0);
    if (grey.width < 3 || grey.height < 3) {
        return result;
    }

    const auto at = [&grey](int x, int y) {
        return static_cast<float>(grey.pixels[static_cast<std::size_t>(y) * grey.width + x]);
    };
    std::vector<float> magnitude(grey.pixels.size(), 0.0f);
    float strongest = 0.0f;
    for (int y = 1; y + 1 < grey.height; ++y) {
        for (int x = 1; x + 1 < grey.width; ++x) {
            const float gx = at(x + 1, y) - at(x - 1, y);
            const float gy = at(x, y + 1) - at(x, y - 1);
            const float value = std::sqrt(gx * gx + gy * gy);
            magnitude[static_cast<std::size_t>(y) * grey.width + x] = value;
            strongest = std::max(strongest, value);
        }
    }
    if (strongest > 0.0f) {
        for (std::size_t i = 0; i < magnitude.size(); ++i) {
            result.pixels[i] = static_cast<std::uint8_t>(
                std::lround(std::clamp(magnitude[i] / strongest, 0.0f, 1.0f) * 255.0f));
        }
    }
    return result;
}

// the same cell histograms the extractor uses
HogCells ComputeHogCells(const Image& prepared, int size) {
    HogCells cells;
    cells.cells_x = std::max(1, size / kHogCellSize);
    cells.cells_y = cells.cells_x;
    cells.histograms = HogCellHistograms(prepared, cells.cells_x, cells.cells_y);
    return cells;
}

Image PcaReconstruct(const PcaExtractor& pca, const std::vector<float>& coefficients, int size,
                     int channels) {
    const std::size_t inputs = pca.InputSize();
    const std::vector<float>& components = pca.Components();
    std::vector<float> values = pca.Mean();
    values.resize(inputs, 0.0f);

    const std::size_t count = inputs == 0 ? 0 : components.size() / inputs;
    for (std::size_t c = 0; c < count && c < coefficients.size(); ++c) {
        const float* direction = components.data() + c * inputs;
        for (std::size_t i = 0; i < inputs; ++i) {
            values[i] += coefficients[c] * direction[i];
        }
    }

    Image image;
    image.width = size;
    image.height = size;
    image.channels = channels;
    image.pixels.resize(static_cast<std::size_t>(size) * size * channels, 0);
    for (std::size_t i = 0; i < image.pixels.size() && i < values.size(); ++i) {
        image.pixels[i] =
            static_cast<std::uint8_t>(std::lround(std::clamp(values[i], 0.0f, 1.0f) * 255.0f));
    }
    return image;
}

Image PcaComponentImage(const PcaExtractor& pca, int component, int size, int channels) {
    const std::size_t inputs = pca.InputSize();
    const std::vector<float>& components = pca.Components();
    if (inputs == 0 || component < 0 ||
        (static_cast<std::size_t>(component) + 1) * inputs > components.size()) {
        return {};
    }
    const auto begin = components.begin() +
                       static_cast<std::ptrdiff_t>(static_cast<std::size_t>(component) * inputs);
    return WeightsToHeatmap(std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(inputs)),
                            size, channels);
}

namespace {
struct HogPosition {
    int cell_x = 0;
    int cell_y = 0;
    int bin = 0;
};

std::optional<HogPosition> LocateHog(std::size_t index, int size) {
    const int cells = std::max(1, size / kHogCellSize);
    const int blocks = std::max(1, cells - 1);
    const std::size_t per_block = 4 * kHogBins;
    const std::size_t block = index / per_block;
    const auto block_count = static_cast<std::size_t>(blocks);
    if (block >= block_count * block_count) {
        return std::nullopt;
    }
    const std::size_t within = index % per_block;
    const int quarter = static_cast<int>(within / kHogBins);
    HogPosition position;
    position.cell_x = std::min(static_cast<int>(block % block_count) + quarter % 2, cells - 1);
    position.cell_y = std::min(static_cast<int>(block / block_count) + quarter / 2, cells - 1);
    position.bin = static_cast<int>(within % kHogBins);
    return position;
}

}

std::vector<float> HogFeaturesPerCell(const std::vector<float>& features, int size) {
    const int cells = std::max(1, size / kHogCellSize);
    std::vector<float> sums(static_cast<std::size_t>(cells * cells * kHogBins), 0.0f);
    std::vector<int> counts(sums.size(), 0);
    for (std::size_t i = 0; i < features.size(); ++i) {
        const std::optional<HogPosition> position = LocateHog(i, size);
        if (!position) {
            return {};
        }
        const auto at = static_cast<std::size_t>((position->cell_y * cells + position->cell_x) * kHogBins + position->bin);
        sums[at] += features[i];
        ++counts[at];
    }
    for (std::size_t i = 0; i < sums.size(); ++i) {
        sums[i] = counts[i] > 0 ? sums[i] / static_cast<float>(counts[i]) : 0.0f;
    }
    return sums;
}

namespace {
const char* const kChannelNames[] = {"red", "green", "blue"};
const char* const kChannelNamesUk[] = {"червоний", "зелений", "синій"};

}

std::string DescribeFeature(FeatureKind kind, std::size_t index, const PreprocessSpec& spec,
                            Language language) {
    const bool uk = language == Language::kUkrainian;
    const char* const* channel_names = uk ? kChannelNamesUk : kChannelNames;
    char text[128];
    const auto channels = static_cast<std::size_t>(spec.Channels());
    const auto side = static_cast<std::size_t>(spec.size);
    switch (kind) {
        case FeatureKind::kRawPixels: {
            const std::size_t pixel = index / channels;
            const int x = static_cast<int>(pixel % side);
            const int y = static_cast<int>(pixel / side);
            if (channels == 1) {
                std::snprintf(text, sizeof(text), uk ? "піксель %d, %d" : "pixel %d, %d", x, y);
            } else {
                std::snprintf(text, sizeof(text), uk ? "піксель %d, %d (%s)" : "pixel %d, %d (%s)", x, y,
                              channel_names[index % channels % 3]);
            }
            return text;
        }
        case FeatureKind::kHog: {
            const std::optional<HogPosition> position = LocateHog(index, spec.size);
            if (!position) {
                break;
            }
            const int from = position->bin * 180 / kHogBins;
            std::snprintf(text, sizeof(text),
                          uk ? "квадрат %d, %d: напрямок %d (%d-%d град)" : "square %d, %d: direction %d (%d-%d deg)",
                          position->cell_x, position->cell_y, position->bin + 1, from, from + 180 / kHogBins);
            return text;
        }
        case FeatureKind::kColorHistogram: {
            constexpr std::size_t kBins = 32;
            const std::size_t channel = index / kBins;
            const int from = static_cast<int>(index % kBins) * 256 / static_cast<int>(kBins);
            std::snprintf(text, sizeof(text), uk ? "%s, яскравість %d-%d" : "%s brightness %d-%d",
                          channels == 1 ? (uk ? "сірий" : "grey") : channel_names[channel % 3], from,
                          from + 256 / static_cast<int>(kBins) - 1);
            return text;
        }
        case FeatureKind::kPca:
            std::snprintf(text, sizeof(text), uk ? "шаблон PCA %zu" : "PCA pattern %zu", index + 1);
            return text;
    }
    std::snprintf(text, sizeof(text), uk ? "ознака %zu" : "feature %zu", index + 1);
    return text;
}

std::optional<PixelBox> FeatureLocation(FeatureKind kind, std::size_t index,
                                        const PreprocessSpec& spec) {
    if (kind == FeatureKind::kRawPixels) {
        const std::size_t pixel = index / static_cast<std::size_t>(spec.Channels());
        const auto side = static_cast<std::size_t>(spec.size);
        return PixelBox{static_cast<int>(pixel % side), static_cast<int>(pixel / side), 1, 1};
    }
    if (kind == FeatureKind::kHog) {
        const std::optional<HogPosition> position = LocateHog(index, spec.size);
        if (!position) {
            return std::nullopt;
        }
        return PixelBox{position->cell_x * kHogCellSize, position->cell_y * kHogCellSize,
                        kHogCellSize, kHogCellSize};
    }
    return std::nullopt;
}

std::vector<Neighbour> KnnNeighbours(const KnnClassifier& knn, const std::vector<float>& features) {
    const std::size_t columns = knn.Columns();
    const std::vector<int>& labels = knn.StoredLabels();
    if (columns == 0 || features.size() != columns) {
        return {};
    }
    std::vector<Neighbour> all(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        all[i].stored = i;
        all[i].distance = Distance(features.data(), knn.StoredRows().data() + i * columns, columns,
                                   knn.Params().metric);
        all[i].label = labels[i];
    }
    const std::size_t k =
        std::min(static_cast<std::size_t>(std::max(1, knn.Params().k)), all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(),
                      [](const Neighbour& a, const Neighbour& b) { return a.distance < b.distance; });
    all.resize(k);
    return all;
}

// log of the bell curve at this value
float NaiveBayesTerm(const NaiveBayesClassifier& model, std::size_t label, std::size_t feature,
                     float value) {
    const std::size_t classes = model.LogPriors().size();
    if (classes == 0 || label >= classes) {
        return 0.0f;
    }
    const std::size_t columns = model.Means().size() / classes;
    if (feature >= columns) {
        return 0.0f;
    }
    constexpr float kLogTwoPi = 1.8378771f;
    const float variance = model.Variances()[label * columns + feature];
    const float diff = value - model.Means()[label * columns + feature];
    return -0.5f * (kLogTwoPi + std::log(variance) + diff * diff / variance);
}

std::vector<float> NaiveBayesEvidence(const NaiveBayesClassifier& model,
                                      const std::vector<float>& features, std::size_t for_class,
                                      std::size_t against) {
    const std::vector<float>& means = model.Means();
    const std::vector<float>& variances = model.Variances();
    const std::size_t columns = features.size();
    if (columns == 0 || (std::max(for_class, against) + 1) * columns > means.size()) {
        return {};
    }
    const auto log_density = [&](std::size_t label, std::size_t c) {
        const float variance = variances[label * columns + c];
        const float diff = features[c] - means[label * columns + c];
        return -0.5f * (std::log(variance) + diff * diff / variance);
    };
    std::vector<float> evidence(columns);
    for (std::size_t c = 0; c < columns; ++c) {
        evidence[c] = log_density(for_class, c) - log_density(against, c);
    }
    return evidence;
}

std::vector<float> LinearContributions(const Classifier& model, const std::vector<float>& features,
                                       std::size_t class_index) {
    if (dynamic_cast<const SoftmaxClassifier*>(&model) == nullptr &&
        dynamic_cast<const SvmClassifier*>(&model) == nullptr) {
        return {};
    }
    const std::vector<float> weights = ClassWeights(model, class_index);
    if (weights.size() != features.size()) {
        return {};
    }
    std::vector<float> contributions(features.size());
    for (std::size_t c = 0; c < features.size(); ++c) {
        contributions[c] = weights[c] * features[c];
    }
    return contributions;
}

std::vector<TreeStep> TreePath(const DecisionTreeClassifier& tree,
                               const std::vector<float>& features) {
    std::vector<TreeStep> path;
    const auto& nodes = tree.Nodes();
    int index = 0;
    while (index >= 0 && static_cast<std::size_t>(index) < nodes.size() &&
           path.size() <= nodes.size()) {
        const DecisionTreeClassifier::Node& node = nodes[static_cast<std::size_t>(index)];
        TreeStep step;
        step.node = index;
        if (node.feature < 0 || static_cast<std::size_t>(node.feature) >= features.size()) {
            path.push_back(step);
            break;
        }
        step.feature = node.feature;
        step.threshold = node.threshold;
        step.value = features[static_cast<std::size_t>(node.feature)];
        step.went_left = step.value <= node.threshold;
        path.push_back(step);
        index = step.went_left ? node.left : node.right;
    }
    return path;
}

std::vector<int> ForestVotes(const RandomForestClassifier& forest,
                             const std::vector<float>& features) {
    std::vector<int> votes;
    votes.reserve(forest.Trees().size());
    for (const DecisionTreeClassifier& tree : forest.Trees()) {
        votes.push_back(tree.Predict(features.data(), features.size()).label);
    }
    return votes;
}

Image RawFeaturesToImage(const float* features, int size, int channels) {
    Image image;
    image.width = size;
    image.height = size;
    image.channels = channels;
    image.pixels.resize(static_cast<std::size_t>(size) * size * channels);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        image.pixels[i] =
            static_cast<std::uint8_t>(std::lround(std::clamp(features[i], 0.0f, 1.0f) * 255.0f));
    }
    return image;
}

Image PlaneToImage(const float* plane, int size) {
    Image image;
    image.width = size;
    image.height = size;
    image.channels = 1;
    const auto count = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    image.pixels.assign(count, 0);
    float largest = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        largest = std::max(largest, plane[i]);
    }
    if (largest > 0.0f) {
        for (std::size_t i = 0; i < count; ++i) {
            image.pixels[i] = static_cast<std::uint8_t>(
                std::lround(std::clamp(plane[i] / largest, 0.0f, 1.0f) * 255.0f));
        }
    }
    return image;
}

Image FilterToImage(const float* weights, int in_channels, int kernel) {
    const auto cells = static_cast<std::size_t>(kernel) * static_cast<std::size_t>(kernel);
    std::vector<float> summed(cells, 0.0f);
    for (int c = 0; c < in_channels; ++c) {
        for (std::size_t i = 0; i < cells; ++i) {
            summed[i] += weights[static_cast<std::size_t>(c) * cells + i];
        }
    }
    return WeightsToHeatmap(summed, kernel, 1);
}

namespace {
float RootMeanSquare(const std::vector<float>& values) {
    if (values.empty()) {
        return 0.0f;
    }
    double sum = 0.0;
    for (float value : values) {
        sum += static_cast<double>(value) * value;
    }
    return static_cast<float>(std::sqrt(sum / static_cast<double>(values.size())));
}

LayerStep Describe(std::string name, const std::vector<float>& weights,
                   const std::vector<float>& bias, const std::vector<float>& gradient) {
    LayerStep step;
    step.name = std::move(name);
    step.parameters = weights.size() + bias.size();
    step.weight_size = RootMeanSquare(weights);
    step.gradient_size = RootMeanSquare(gradient);
    return step;
}

void Descend(std::vector<float>& values, const std::vector<float>& gradient, float rate) {
    for (std::size_t i = 0; i < values.size() && i < gradient.size(); ++i) {
        values[i] -= rate * gradient[i];
    }
}

FeatureMatrix OneRow(const std::vector<float>& features, int target) {
    FeatureMatrix matrix;
    matrix.data = features;
    matrix.rows = 1;
    matrix.columns = features.size();
    matrix.labels = {target};
    return matrix;
}

template <typename Model, typename Update>
// one gradient step on one image, with before and after
BackpropStep TakeStep(Model& model, const std::vector<float>& features, int target,
                      Update update) {
    BackpropStep step;
    step.target = target;
    step.before = model.Predict(features.data(), features.size()).scores;
    if (target < 0 || static_cast<std::size_t>(target) >= step.before.size()) {
        return step;
    }
    const auto wanted = static_cast<std::size_t>(target);
    step.loss_before = -std::log(std::max(step.before[wanted], 1e-12f));
    step.output_error = step.before;
    step.output_error[wanted] -= 1.0f;

    update(OneRow(features, target), step);

    step.after = model.Predict(features.data(), features.size()).scores;
    step.loss_after = -std::log(std::max(step.after[wanted], 1e-12f));
    return step;
}

class SoftmaxTrainer : public SingleImageTrainer {
public:
    explicit SoftmaxTrainer(const SoftmaxClassifier& model) : model_(model) {}

    BackpropStep Step(const std::vector<float>& features, int target,
                      float rate_scale) override {
        ++steps_;
        return TakeStep(model_, features, target, [this, rate_scale](const FeatureMatrix& row, BackpropStep& step) {
            std::vector<float> weight_gradient;
            std::vector<float> bias_gradient;
            model_.LossAndGradient(row, {0}, weight_gradient, bias_gradient);
            step.learning_rate = rate_scale * model_.Params().learning_rate /
                                 static_cast<float>(std::max<std::size_t>(row.columns, 1));
            step.layers.push_back(
                Describe("output: one weight per feature and class", model_.Weights(),
                         model_.MutableBias(), weight_gradient));
            Descend(model_.MutableWeights(), weight_gradient, step.learning_rate);
            Descend(model_.MutableBias(), bias_gradient, step.learning_rate);
        });
    }
    const Classifier& Model() const override { return model_; }

private:
    SoftmaxClassifier model_;
};

class MlpTrainer : public SingleImageTrainer {
public:
    explicit MlpTrainer(const MlpClassifier& model) : model_(model) {}

    BackpropStep Step(const std::vector<float>& features, int target,
                      float rate_scale) override {
        ++steps_;
        return TakeStep(model_, features, target, [this, rate_scale](const FeatureMatrix& row, BackpropStep& step) {
            std::vector<MlpClassifier::Layer> gradients;
            model_.LossAndGradient(row, {0}, gradients);
            step.learning_rate = rate_scale * model_.Params().learning_rate;
            std::vector<MlpClassifier::Layer>& layers = model_.MutableLayers();
            for (std::size_t index = layers.size(); index-- > 0;) {
                char name[80];
                if (index + 1 == layers.size()) {
                    std::snprintf(name, sizeof(name), "output: %zu classes", layers[index].outputs);
                } else {
                    std::snprintf(name, sizeof(name), "hidden %zu: %zu neurons", index + 1,
                                  layers[index].outputs);
                }
                step.layers.push_back(Describe(name, layers[index].weights, layers[index].bias,
                                               gradients[index].weights));
            }
            for (std::size_t index = 0; index < layers.size(); ++index) {
                Descend(layers[index].weights, gradients[index].weights, step.learning_rate);
                Descend(layers[index].bias, gradients[index].bias, step.learning_rate);
            }
        });
    }
    const Classifier& Model() const override { return model_; }

private:
    MlpClassifier model_;
};

class CnnTrainer : public SingleImageTrainer {
public:
    explicit CnnTrainer(const CnnClassifier& model) : model_(model) {}

    BackpropStep Step(const std::vector<float>& features, int target,
                      float rate_scale) override {
        ++steps_;
        return TakeStep(model_, features, target, [this, rate_scale](const FeatureMatrix& row, BackpropStep& step) {
            CnnClassifier::Gradients gradients;
            model_.LossAndGradient(row, {0}, gradients);
            step.learning_rate = rate_scale * model_.Params().learning_rate;

            char name[80];
            std::snprintf(name, sizeof(name), "output: %zu classes", model_.Dense().outputs);
            step.layers.push_back(Describe(name, model_.Dense().weights, model_.Dense().bias,
                                           gradients.dense.weights));
            if (!model_.Hidden().weights.empty()) {
                std::snprintf(name, sizeof(name), "hidden: %zu neurons", model_.Hidden().outputs);
                step.layers.push_back(Describe(name, model_.Hidden().weights, model_.Hidden().bias,
                                               gradients.hidden.weights));
            }
            std::snprintf(name, sizeof(name), "convolution 2: %d filters %dx%d",
                          model_.Second().filters, model_.Second().kernel, model_.Second().kernel);
            step.layers.push_back(Describe(name, model_.Second().weights, model_.Second().bias,
                                           gradients.second.weights));
            std::snprintf(name, sizeof(name), "convolution 1: %d filters %dx%d",
                          model_.First().filters, model_.First().kernel, model_.First().kernel);
            step.layers.push_back(Describe(name, model_.First().weights, model_.First().bias,
                                           gradients.first.weights));
            step.first_filter_gradient = gradients.first.weights;
            step.filters = model_.First().filters;
            step.kernel = model_.First().kernel;
            step.in_channels = model_.First().in_channels;

            const float rate = step.learning_rate;
            Descend(model_.MutableFirst().weights, gradients.first.weights, rate);
            Descend(model_.MutableFirst().bias, gradients.first.bias, rate);
            Descend(model_.MutableSecond().weights, gradients.second.weights, rate);
            Descend(model_.MutableSecond().bias, gradients.second.bias, rate);
            Descend(model_.MutableHidden().weights, gradients.hidden.weights, rate);
            Descend(model_.MutableHidden().bias, gradients.hidden.bias, rate);
            Descend(model_.MutableDense().weights, gradients.dense.weights, rate);
            Descend(model_.MutableDense().bias, gradients.dense.bias, rate);
        });
    }
    const Classifier& Model() const override { return model_; }

private:
    CnnClassifier model_;
};

}

std::unique_ptr<SingleImageTrainer> SingleImageTrainer::Create(const Classifier& model) {
    if (const auto* softmax = dynamic_cast<const SoftmaxClassifier*>(&model)) {
        return std::make_unique<SoftmaxTrainer>(*softmax);
    }
    if (const auto* mlp = dynamic_cast<const MlpClassifier*>(&model)) {
        return std::make_unique<MlpTrainer>(*mlp);
    }
    if (const auto* cnn = dynamic_cast<const CnnClassifier*>(&model)) {
        return std::make_unique<CnnTrainer>(*cnn);
    }
    return nullptr;
}

}
