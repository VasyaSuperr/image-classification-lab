// Decision tree and random forest.
#pragma once

#include "ic/classifier.h"

#include <iosfwd>

#include <cstdint>
#include <random>

namespace ic {
enum class SplitCriterion {
    kGini,
    kEntropy,
};

const char* SplitCriterionName(SplitCriterion criterion);

struct TreeParams {
    int max_depth = 12;
    int min_samples_leaf = 1;
    SplitCriterion criterion = SplitCriterion::kGini;
    int features_per_split = 0;
    std::uint32_t seed = 1;
};

// binary tree grown greedily
class DecisionTreeClassifier : public Classifier {
public:
    explicit DecisionTreeClassifier(const TreeParams& params = {});

    void SetParams(const TreeParams& params) { params_ = params; }
    const TreeParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Decision tree"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;

    // a question (feature, threshold) or a leaf with class shares
    struct Node {
        int feature = -1;
        float threshold = 0.0f;
        int left = -1;
        int right = -1;
        std::vector<float> distribution;
    };

    const std::vector<Node>& Nodes() const { return nodes_; }
    int Depth() const;

private:
    int Grow(const FeatureMatrix& features, std::vector<std::size_t>& rows, int depth,
             std::mt19937& rng, const TrainingContext& context);

    TreeParams params_;
    std::vector<Node> nodes_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

struct ForestParams {
    int tree_count = 25;
    TreeParams tree;
    float sample_fraction = 1.0f;
    std::uint32_t seed = 1;
    int thread_count = 1;
};

// many trees on random samples, answers averaged
class RandomForestClassifier : public Classifier {
public:
    explicit RandomForestClassifier(const ForestParams& params = {});

    void SetParams(const ForestParams& params) { params_ = params; }
    const ForestParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Random forest"; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;

    std::size_t TreeCount() const { return trees_.size(); }
    const std::vector<DecisionTreeClassifier>& Trees() const { return trees_; }

private:
    ForestParams params_;
    std::vector<DecisionTreeClassifier> trees_;
    std::size_t class_count_ = 0;
};

}
