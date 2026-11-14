// Stratified splits.
#include "ic/split.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

namespace ic {
namespace {
std::map<int, std::vector<std::size_t>> GroupByLabel(const std::vector<int>& labels,
                                                     std::uint32_t seed) {
    std::map<int, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        groups[labels[i]].push_back(i);
    }

    std::mt19937 rng(seed);
    for (auto& [label, indices] : groups) {
        std::shuffle(indices.begin(), indices.end(), rng);
    }
    return groups;
}

}

// the same share of every class goes to the test part
Split StratifiedSplit(const std::vector<int>& labels, float test_fraction,
                      std::uint32_t seed) {
    Split split;
    if (labels.empty()) {
        return split;
    }

    const float fraction = std::clamp(test_fraction, 0.0f, 1.0f);

    for (const auto& [label, indices] : GroupByLabel(labels, seed)) {
        std::size_t test_count =
            static_cast<std::size_t>(std::llround(indices.size() * fraction));

        if (fraction > 0.0f && test_count == 0) {
            test_count = 1;
        }
        if (test_count >= indices.size() && indices.size() > 1) {
            test_count = indices.size() - 1;
        }

        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (i < test_count) {
                split.test.push_back(indices[i]);
            } else {
                split.train.push_back(indices[i]);
            }
        }
    }

    std::sort(split.train.begin(), split.train.end());
    std::sort(split.test.begin(), split.test.end());
    return split;
}

std::vector<std::vector<std::size_t>> StratifiedFolds(const std::vector<int>& labels,
                                                      int fold_count, std::uint32_t seed) {
    if (fold_count < 2 || labels.empty()) {
        return {};
    }

    std::vector<std::vector<std::size_t>> folds(static_cast<std::size_t>(fold_count));

    for (const auto& [label, indices] : GroupByLabel(labels, seed)) {
        for (std::size_t i = 0; i < indices.size(); ++i) {
            folds[i % folds.size()].push_back(indices[i]);
        }
    }

    for (auto& fold : folds) {
        std::sort(fold.begin(), fold.end());
    }
    return folds;
}

Split SplitForFold(const std::vector<std::vector<std::size_t>>& folds,
                   std::size_t fold_index) {
    Split split;
    for (std::size_t i = 0; i < folds.size(); ++i) {
        std::vector<std::size_t>& target = (i == fold_index) ? split.test : split.train;
        target.insert(target.end(), folds[i].begin(), folds[i].end());
    }

    std::sort(split.train.begin(), split.train.end());
    std::sort(split.test.begin(), split.test.end());
    return split;
}

}
