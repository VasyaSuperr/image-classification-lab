// Decision tree and random forest.
#include "ic/tree.h"

#include "ic/parallel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include "common_types.h"

namespace ic {
namespace {
// неоднорідність групи: Джині або ентропія
float Impurity(const IndexVec& counts, Index total,
               SplitCriterion criterion) {
    if (total == 0) {
        return 0.0f;
    }

    float impurity = 0.0f;
    for (Index count : counts) {
        if (count == 0) {
            continue;
        }
        const float p = AsFloat(count) / AsFloat(total);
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

// перебір ознак і порогів, найчистіше розбиття, рекурсія
int DecisionTreeClassifier::Grow(const FeatureMatrix& features,
                                 IndexVec& rows, int depth, std::mt19937& rng,
                                 const TrainingContext& context) {
    const int index = static_cast<int>(nodes_.size());
    nodes_.push_back(Node{});

    IndexVec counts(class_count_, 0);
    for (Index row : rows) {
        const int label = features.labels[row];
        if (label >= 0 && AsIndex(label) < class_count_) {
            ++counts[AsIndex(label)];
        }
    }

    FloatVec distribution(class_count_, 0.0f);
    for (const Index i : Indices(class_count_)) {
        distribution[i] = AsFloat(counts[i]) / AsFloat(rows.size());
    }
    nodes_[AsIndex(index)].distribution = distribution;

    const bool pure = std::count_if(counts.begin(), counts.end(),
                                    [](Index c) { return c > 0; }) <= 1;
    if (pure || depth >= params_.max_depth ||
        rows.size() <= AsIndex(std::max(1, params_.min_samples_leaf)) * 2 ||
        context.Cancelled()) {
        return index;
    }

    IndexVec candidates(columns_);
    std::iota(candidates.begin(), candidates.end(), 0);
    if (params_.features_per_split > 0 &&
        AsIndex(params_.features_per_split) < columns_) {
        std::shuffle(candidates.begin(), candidates.end(), rng);
        candidates.resize(AsIndex(params_.features_per_split));
    }

    const float parent_impurity = Impurity(counts, rows.size(), params_.criterion);

    int best_feature = -1;
    float best_threshold = 0.0f;
    float best_gain = 1e-7f;

    std::vector<std::pair<float, int>> values;
    values.reserve(rows.size());

    for (Index feature : candidates) {
        values.clear();
        for (Index row : rows) {
            values.emplace_back(features.Row(row)[feature], features.labels[row]);
        }
        std::sort(values.begin(), values.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

        IndexVec left(class_count_, 0);
        IndexVec right = counts;

        for (Index i = 0; i + 1 < values.size(); ++i) {
            const int label = values[i].second;
            if (label >= 0 && AsIndex(label) < class_count_) {
                ++left[AsIndex(label)];
                --right[AsIndex(label)];
            }

            if (values[i].first == values[i + 1].first) {
                continue;
            }

            const Index left_total = i + 1;
            const Index right_total = values.size() - left_total;
            if (left_total < AsIndex(std::max(1, params_.min_samples_leaf)) ||
                right_total < AsIndex(std::max(1, params_.min_samples_leaf))) {
                continue;
            }

            const float weighted =
                (AsFloat(left_total) * Impurity(left, left_total, params_.criterion) +
                 AsFloat(right_total) *
                     Impurity(right, right_total, params_.criterion)) /
                AsFloat(values.size());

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

    IndexVec left_rows;
    IndexVec right_rows;
    left_rows.reserve(rows.size());
    right_rows.reserve(rows.size());

    for (Index row : rows) {
        if (features.Row(row)[AsIndex(best_feature)] <= best_threshold) {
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

    Node& node = nodes_[AsIndex(index)];
    node.feature = best_feature;
    node.threshold = best_threshold;
    node.left = left_index;
    node.right = right_index;

    return index;
}

void DecisionTreeClassifier::Fit(const FeatureMatrix& features,
                                 const IndexVec& rows, Index class_count,
                                 const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    nodes_.clear();

    if (rows.empty()) {
        return;
    }

    IndexVec working = rows;
    std::mt19937 rng(params_.seed);
    Grow(features, working, 0, rng, context);

    context.Report(1.0f);
}

// спуск від кореня до листка
Prediction DecisionTreeClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (nodes_.empty() || count != columns_) {
        return prediction;
    }

    int index = 0;
    while (nodes_[AsIndex(index)].feature >= 0) {
        const Node& node = nodes_[AsIndex(index)];
        index = features[AsIndex(node.feature)] <= node.threshold ? node.left
                                                                                  : node.right;
    }

    prediction.scores = nodes_[AsIndex(index)].distribution;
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

// кожне дерево - власна бутстреп-вибірка та sqrt(n) ознак на розбиття
void RandomForestClassifier::Fit(const FeatureMatrix& features,
                                 const IndexVec& rows, Index class_count,
                                 const TrainingContext& context) {
    class_count_ = class_count;
    trees_.clear();

    if (rows.empty()) {
        return;
    }

    const int tree_count = std::max(1, params_.tree_count);
    std::mt19937 rng(params_.seed);
    std::uniform_int_distribution<Index> pick(0, rows.size() - 1);

    const Index sample_size = std::max<Index>(
        1, AsIndex(AsFloat(rows.size()) *
                                    std::clamp(params_.sample_fraction, 0.1f, 1.0f)));

    TreeParams tree_params = params_.tree;
    if (tree_params.features_per_split <= 0) {
        tree_params.features_per_split =
            std::max(1, static_cast<int>(std::sqrt(static_cast<double>(features.columns))));
    }

    std::vector<IndexVec> bootstraps(AsIndex(tree_count));
    for (const int i : Steps(tree_count)) {
        IndexVec& bootstrap = bootstraps[AsIndex(i)];
        bootstrap.reserve(sample_size);
        for ([[maybe_unused]] const Index s : Indices(sample_size)) {
            bootstrap.push_back(rows[pick(rng)]);
        }
    }

    trees_.resize(AsIndex(tree_count));
    std::atomic<int> grown{0};

    ParallelFor(
        AsIndex(tree_count),
        [&](Index i) {
            if (context.Cancelled()) {
                return;
            }

            TreeParams seeded = tree_params;
            seeded.seed = params_.seed + static_cast<std::uint32_t>(i) * 7919u;

            DecisionTreeClassifier tree(seeded);
            tree.Fit(features, bootstraps[i], class_count, TrainingContext{});
            trees_[i] = std::move(tree);

            context.Report(AsFloat(grown.fetch_add(1) + 1) /
                           AsFloat(tree_count));
        },
        params_.thread_count);
}

// усереднення часток класів у листках
Prediction RandomForestClassifier::Predict(const float* features, Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (trees_.empty()) {
        return prediction;
    }

    for (const DecisionTreeClassifier& tree : trees_) {
        const Prediction vote = tree.Predict(features, count);
        for (Index i = 0; i < prediction.scores.size() && i < vote.scores.size(); ++i) {
            prediction.scores[i] += vote.scores[i];
        }
    }

    for (float& score : prediction.scores) {
        score /= AsFloat(trees_.size());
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
