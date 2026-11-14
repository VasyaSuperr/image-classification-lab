// Quality measures.
#include "ic/metrics.h"

#include <algorithm>
#include <sstream>

namespace ic {
// plain average of the per-class F1
float EvaluationResult::MacroF1() const {
    if (per_class.empty()) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (const ClassMetrics& metrics : per_class) {
        sum += metrics.f1;
    }
    return sum / static_cast<float>(per_class.size());
}

// fill the confusion matrix, then precision, recall and F1 per class
EvaluationResult Evaluate(const std::vector<int>& actual, const std::vector<int>& predicted,
                          std::size_t class_count) {
    EvaluationResult result;
    result.class_count = class_count;
    result.confusion.assign(class_count * class_count, 0);
    result.per_class.assign(class_count, ClassMetrics{});

    const std::size_t count = std::min(actual.size(), predicted.size());
    std::size_t correct = 0;

    for (std::size_t i = 0; i < count; ++i) {
        const int a = actual[i];
        const int p = predicted[i];
        if (a < 0 || p < 0 || static_cast<std::size_t>(a) >= class_count ||
            static_cast<std::size_t>(p) >= class_count) {
            continue;
        }

        ++result.confusion[static_cast<std::size_t>(a) * class_count +
                           static_cast<std::size_t>(p)];
        if (a == p) {
            ++correct;
        }
    }

    result.accuracy = count == 0 ? 0.0f : static_cast<float>(correct) / static_cast<float>(count);

    for (std::size_t label = 0; label < class_count; ++label) {
        std::size_t true_positive = result.At(label, label);
        std::size_t actual_total = 0;
        std::size_t predicted_total = 0;

        for (std::size_t other = 0; other < class_count; ++other) {
            actual_total += result.At(label, other);
            predicted_total += result.At(other, label);
        }

        ClassMetrics& metrics = result.per_class[label];
        metrics.support = actual_total;
        metrics.precision = predicted_total == 0
                                ? 0.0f
                                : static_cast<float>(true_positive) /
                                      static_cast<float>(predicted_total);
        metrics.recall = actual_total == 0 ? 0.0f
                                           : static_cast<float>(true_positive) /
                                                 static_cast<float>(actual_total);
        const float denominator = metrics.precision + metrics.recall;
        metrics.f1 = denominator <= 0.0f
                         ? 0.0f
                         : 2.0f * metrics.precision * metrics.recall / denominator;
    }

    return result;
}

std::string ToCsv(const EvaluationResult& result,
                  const std::vector<std::string>& class_names) {
    std::ostringstream out;
    out << "class,precision,recall,f1,support\n";

    for (std::size_t label = 0; label < result.per_class.size(); ++label) {
        const std::string name = label < class_names.size()
                                     ? class_names[label]
                                     : std::to_string(label);
        const ClassMetrics& metrics = result.per_class[label];
        out << name << ',' << metrics.precision << ',' << metrics.recall << ','
            << metrics.f1 << ',' << metrics.support << '\n';
    }

    out << "accuracy," << result.accuracy << ",,,\n";
    out << "macro_f1," << result.MacroF1() << ",,,\n";
    return out.str();
}

}
