// Checks the numbers in an assistant's answer against what it was shown.
#pragma once

#include "ic/experiment.h"

#include <string>
#include <vector>

namespace ic {
// a number from the answer and where it was found
struct CheckedNumber {
    std::string text;
    double value = 0.0;
    bool confirmed = false;
    std::string source;
};

// advice of the form "parameter = value"
struct SuggestedValue {
    std::string parameter;
    float value = 0.0f;
};

struct AnswerCheck {
    std::vector<CheckedNumber> numbers;
    std::vector<ClassifierKind> classifiers;
    std::vector<FeatureKind> features;
    std::vector<SuggestedValue> suggestions;

    std::size_t Confirmed() const;
    std::size_t Unconfirmed() const { return numbers.size() - Confirmed(); }
};

// looks every number up in the context
AnswerCheck CheckAnswer(const std::string& answer, const std::string& context,
                        ClassifierKind selected);

// non-empty when the answer mixes languages
std::string MixedLanguage(const std::string& answer);

std::string LowerUtf8(const std::string& text);

}
