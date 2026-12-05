// Quality measures.
#include "ic/metrics.h"

#include <algorithm>
#include <sstream>
#include "common_types.h"

namespace ic {
// просте середнє F1 по класах
float EvaluationResult::MacroF1() const {
    if (per_class.empty()) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (const ClassMetrics& metrics : per_class) {
        sum += metrics.f1;
    }
    return sum / AsFloat(per_class.size());
}

// матриця помилок, потім точність, повнота й F1 для кожного класу
EvaluationResult Evaluate(const std::vector<int>& actual, const std::vector<int>& predicted,
                          Index class_count) {
    EvaluationResult result;
    result.class_count = class_count;
    result.confusion.assign(class_count * class_count, 0);
    result.per_class.assign(class_count, ClassMetrics{});

    const Index count = std::min(actual.size(), predicted.size());
    Index correct = 0;

    for (const Index i : Indices(count)) {
        const int a = actual[i];
        const int p = predicted[i];
        if (a < 0 || p < 0 || AsIndex(a) >= class_count ||
            AsIndex(p) >= class_count) {
            continue;
        }

        ++result.confusion[AsIndex(a) * class_count +
                           AsIndex(p)];
        if (a == p) {
            ++correct;
        }
    }

    result.accuracy = count == 0 ? 0.0f : AsFloat(correct) / AsFloat(count);

    for (const Index label : Indices(class_count)) {
        Index true_positive = result.At(label, label);
        Index actual_total = 0;
        Index predicted_total = 0;

        for (const Index other : Indices(class_count)) {
            actual_total += result.At(label, other);
            predicted_total += result.At(other, label);
        }

        ClassMetrics& metrics = result.per_class[label];
        metrics.support = actual_total;
        metrics.precision = predicted_total == 0
                                ? 0.0f
                                : AsFloat(true_positive) /
                                      AsFloat(predicted_total);
        metrics.recall = actual_total == 0 ? 0.0f
                                           : AsFloat(true_positive) /
                                                 AsFloat(actual_total);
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

    for (const Index label : Indices(result.per_class.size())) {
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
