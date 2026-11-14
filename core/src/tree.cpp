// Decision tree and random forest.
#include "ic/tree.h"

#include "ic/parallel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>

namespace ic {
namespace {
// Gini or entropy of a group
float Impurity(const std::vector<std::size_t>& counts, std::size_t total,
               SplitCriterion criterion) {
    if (total == 0) {
        return 0.0f;
    }

    float impurity = 0.0f;
    for (std::size_t count : counts) {
        if (count == 0) {
            continue;
        }
        const float p = static_cast<float>(count) / static_cast<float>(total);
        if (criterion == SplitCriterion::kEntropy) {
            impurity -= p * std::log2(p);
        } else {
            impurity += p * p;
        }
    }

    return criterion == SplitCriterion::kEntropy ? impurity : 1.0f - impurity;
}

}

const char* SplitCriterionName(SplitCriterion criterion) {
    return criterion == SplitCriterion::kEntropy ? "Entropy" : "Gini";
}

DecisionTreeClassifier::DecisionTreeClassifier(const TreeParams& params) : params_(params) {}

// try every feature and threshold, keep the purest split, recurse
int DecisionTreeClassifier::Grow(const FeatureMatrix& features,
                                 std::vector<std::size_t>& rows, int depth, std::mt19937& rng,
                                 const TrainingContext& context) {
    const int index = static_cast<int>(nodes_.size());
    nodes_.push_back(Node{});

    std::vector<std::size_t> counts(class_count_, 0);
    for (std::size_t row : rows) {
        const int label = features.labels[row];
        if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
            ++counts[static_cast<std::size_t>(label)];
        }
    }

    std::vector<float> distribution(class_count_, 0.0f);
    for (std::size_t i = 0; i < class_count_; ++i) {
        distribution[i] = static_cast<float>(counts[i]) / static_cast<float>(rows.size());
    }
    nodes_[static_cast<std::size_t>(index)].distribution = distribution;

    const bool pure = std::count_if(counts.begin(), counts.end(),
                                    [](std::size_t c) { return c > 0; }) <= 1;
    if (pure || depth >= params_.max_depth ||
        rows.size() <= static_cast<std::size_t>(std::max(1, params_.min_samples_leaf)) * 2 ||
        context.Cancelled()) {
        return index;
    }

    std::vector<std::size_t> candidates(columns_);
    std::iota(candidates.begin(), candidates.end(), 0);
    if (params_.features_per_split > 0 &&
        static_cast<std::size_t>(params_.features_per_split) < columns_) {
        std::shuffle(candidates.begin(), candidates.end(), rng);
        candidates.resize(static_cast<std::size_t>(params_.features_per_split));
    }

    const float parent_impurity = Impurity(counts, rows.size(), params_.criterion);

    int best_feature = -1;
    float best_threshold = 0.0f;
    float best_gain = 1e-7f;

    std::vector<std::pair<float, int>> values;
    values.reserve(rows.size());

    for (std::size_t feature : candidates) {
        values.clear();
        for (std::size_t row : rows) {
            values.emplace_back(features.Row(row)[feature], features.labels[row]);
        }
        std::sort(values.begin(), values.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

        std::vector<std::size_t> left(class_count_, 0);
        std::vector<std::size_t> right = counts;

        for (std::size_t i = 0; i + 1 < values.size(); ++i) {
            const int label = values[i].second;
            if (label >= 0 && static_cast<std::size_t>(label) < class_count_) {
                ++left[static_cast<std::size_t>(label)];
                --right[static_cast<std::size_t>(label)];
            }

            if (values[i].first == values[i + 1].first) {
                continue;
            }

            const std::size_t left_total = i + 1;
            const std::size_t right_total = values.size() - left_total;
            if (left_total < static_cast<std::size_t>(std::max(1, params_.min_samples_leaf)) ||
                right_total < static_cast<std::size_t>(std::max(1, params_.min_samples_leaf))) {
                continue;
            }

            const float weighted =
                (static_cast<float>(left_total) * Impurity(left, left_total, params_.criterion) +
                 static_cast<float>(right_total) *
                     Impurity(right, right_total, params_.criterion)) /
                static_cast<float>(values.size());

            const float gain = parent_impurity - weighted;
            if (gain > best_gain) {
                best_gain = gain;
                best_feature = static_cast<int>(feature);
                best_threshold = 0.5f * (values[i].first + values[i + 1].first);
            }
        }
    }

    if (best_feature < 0) {
        return index;
    }

    std::vector<std::size_t> left_rows;
    std::vector<std::size_t> right_rows;
    left_rows.reserve(rows.size());
    right_rows.reserve(rows.size());

    for (std::size_t row : rows) {
        if (features.Row(row)[static_cast<std::size_t>(best_feature)] <= best_threshold) {
            left_rows.push_back(row);
        } else {
            right_rows.push_back(row);
        }
    }

    if (left_rows.empty() || right_rows.empty()) {
        return index;
    }

    const int left_index = Grow(features, left_rows, depth + 1, rng, context);
    const int right_index = Grow(features, right_rows, depth + 1, rng, context);

    Node& node = nodes_[static_cast<std::size_t>(index)];
    node.feature = best_feature;
    node.threshold = best_threshold;
    node.left = left_index;
    node.right = right_index;

    return index;
}

void DecisionTreeClassifier::Fit(const FeatureMatrix& features,
                                 const std::vector<std::size_t>& rows, std::size_t class_count,
                                 const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    nodes_.clear();

    if (rows.empty()) {
        return;
    }

    std::vector<std::size_t> working = rows;
    std::mt19937 rng(params_.seed);
    Grow(features, working, 0, rng, context);

    context.Report(1.0f);
}

// walk down to a leaf
Prediction DecisionTreeClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (nodes_.empty() || count != columns_) {
        return prediction;
    }

    int index = 0;
    while (nodes_[static_cast<std::size_t>(index)].feature >= 0) {
        const Node& node = nodes_[static_cast<std::size_t>(index)];
        index = features[static_cast<std::size_t>(node.feature)] <= node.threshold ? node.left
                                                                                  : node.right;
    }

    prediction.scores = nodes_[static_cast<std::size_t>(index)].distribution;
    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

int DecisionTreeClassifier::Depth() const {
    if (nodes_.empty()) {
        return 0;
    }

    std::vector<std::pair<int, int>> stack{{0, 1}};
    int deepest = 0;

    while (!stack.empty()) {
        const auto [index, depth] = stack.back();
        stack.pop_back();
        deepest = std::max(deepest, depth);

        const Node& node = nodes_[static_cast<std::size_t>(index)];
        if (node.feature >= 0) {
            stack.emplace_back(node.left, depth + 1);
            stack.emplace_back(node.right, depth + 1);
        }
    }

    return deepest;
}

std::size_t DecisionTreeClassifier::ModelSizeBytes() const {
    std::size_t total = 0;
    for (const Node& node : nodes_) {
        total += sizeof(Node) + node.distribution.size() * sizeof(float);
    }
    return total;
}

RandomForestClassifier::RandomForestClassifier(const ForestParams& params) : params_(params) {}

// each tree gets its own bootstrap sample and sqrt(n) features per split
void RandomForestClassifier::Fit(const FeatureMatrix& features,
                                 const std::vector<std::size_t>& rows, std::size_t class_count,
                                 const TrainingContext& context) {
    class_count_ = class_count;
    trees_.clear();

    if (rows.empty()) {
        return;
    }

    const int tree_count = std::max(1, params_.tree_count);
    std::mt19937 rng(params_.seed);
    std::uniform_int_distribution<std::size_t> pick(0, rows.size() - 1);

    const std::size_t sample_size = std::max<std::size_t>(
        1, static_cast<std::size_t>(static_cast<float>(rows.size()) *
                                    std::clamp(params_.sample_fraction, 0.1f, 1.0f)));

    TreeParams tree_params = params_.tree;
    if (tree_params.features_per_split <= 0) {
        tree_params.features_per_split =
            std::max(1, static_cast<int>(std::sqrt(static_cast<double>(features.columns))));
    }

    std::vector<std::vector<std::size_t>> bootstraps(static_cast<std::size_t>(tree_count));
    for (int i = 0; i < tree_count; ++i) {
        std::vector<std::size_t>& bootstrap = bootstraps[static_cast<std::size_t>(i)];
        bootstrap.reserve(sample_size);
        for (std::size_t s = 0; s < sample_size; ++s) {
            bootstrap.push_back(rows[pick(rng)]);
        }
    }

    trees_.resize(static_cast<std::size_t>(tree_count));
    std::atomic<int> grown{0};

    ParallelFor(
        static_cast<std::size_t>(tree_count),
        [&](std::size_t i) {
            if (context.Cancelled()) {
                return;
            }

            TreeParams seeded = tree_params;
            seeded.seed = params_.seed + static_cast<std::uint32_t>(i) * 7919u;

            DecisionTreeClassifier tree(seeded);
            tree.Fit(features, bootstraps[i], class_count, TrainingContext{});
            trees_[i] = std::move(tree);

            context.Report(static_cast<float>(grown.fetch_add(1) + 1) /
                           static_cast<float>(tree_count));
        },
        params_.thread_count);
}

// average of the leaves' class shares
Prediction RandomForestClassifier::Predict(const float* features, std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (trees_.empty()) {
        return prediction;
    }

    for (const DecisionTreeClassifier& tree : trees_) {
        const Prediction vote = tree.Predict(features, count);
        for (std::size_t i = 0; i < prediction.scores.size() && i < vote.scores.size(); ++i) {
            prediction.scores[i] += vote.scores[i];
        }
    }

    for (float& score : prediction.scores) {
        score /= static_cast<float>(trees_.size());
    }

    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

std::size_t RandomForestClassifier::ModelSizeBytes() const {
    std::size_t total = 0;
    for (const DecisionTreeClassifier& tree : trees_) {
        total += tree.ModelSizeBytes();
    }
    return total;
}

}
