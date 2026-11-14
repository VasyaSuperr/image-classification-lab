// Train/test splits that keep class proportions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ic {
struct Split {
    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
};

// one holdout split
Split StratifiedSplit(const std::vector<int>& labels, float test_fraction, std::uint32_t seed);

// k folds
std::vector<std::vector<std::size_t>> StratifiedFolds(const std::vector<int>& labels,
                                                      int fold_count, std::uint32_t seed);

Split SplitForFold(const std::vector<std::vector<std::size_t>>& folds, std::size_t fold_index);

}
