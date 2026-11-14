// Accuracy, per-class precision/recall/F1 and the confusion matrix.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ic {
struct ClassMetrics {
    float precision = 0.0f;
    float recall = 0.0f;
    float f1 = 0.0f;
    std::size_t support = 0;
};

struct EvaluationResult {
    float accuracy = 0.0f;
    std::vector<std::size_t> confusion;
    std::size_t class_count = 0;
    std::vector<ClassMetrics> per_class;

    float MacroF1() const;
    std::size_t At(std::size_t actual, std::size_t predicted) const {
        return confusion[actual * class_count + predicted];
    }
};

// compares predictions with the true labels
EvaluationResult Evaluate(const std::vector<int>& actual, const std::vector<int>& predicted,
                          std::size_t class_count);

std::string ToCsv(const EvaluationResult& result, const std::vector<std::string>& class_names);

}
