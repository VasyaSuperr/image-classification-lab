// Finding the numbers of an answer in the context the model saw.
#include "ic/answer_check.h"

#include "ic/sweep.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace ic {
namespace {
bool IsDigit(char c) {
    return c >= '0' && c <= '9';
}

bool IsAsciiWord(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || IsDigit(c) || c == '_';
}

struct Number {
    std::size_t begin = 0;
    std::size_t end = 0;
    double value = 0.0;
    double step = 1.0;
    bool percent = false;
    bool unit = false;
    std::size_t line = 0;
};

bool StartsWith(const std::string& text, std::size_t at, const char* prefix) {
    return text.compare(at, std::char_traits<char>::length(prefix), prefix) == 0;
}

Number ReadNumber(const std::string& text, std::size_t at, bool comma_decimal) {
    Number number;
    number.begin = at;
    std::string digits;
    std::size_t i = at;
    while (i < text.size() && IsDigit(text[i])) {
        digits += text[i++];
    }
    int decimals = 0;
    if (i + 1 < text.size() && (text[i] == '.' || (comma_decimal && text[i] == ',')) &&
        IsDigit(text[i + 1])) {
        digits += '.';
        ++i;
        while (i < text.size() && IsDigit(text[i])) {
            digits += text[i++];
            ++decimals;
        }
    }
    int exponent = 0;
    if (i + 1 < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        std::size_t j = i + 1;
        if (j < text.size() && (text[j] == '+' || text[j] == '-')) {
            ++j;
        }
        if (j < text.size() && IsDigit(text[j])) {
            exponent = std::atoi(text.c_str() + i + 1);
            digits += text.substr(i, j - i);
            while (j < text.size() && IsDigit(text[j])) {
                digits += text[j++];
            }
            i = j;
        }
    }
    number.end = i;
    number.value = std::strtod(digits.c_str(), nullptr);
    number.step = std::pow(10.0, exponent - decimals);

    std::size_t after = i;
    if (after < text.size() && text[after] == ' ') {
        ++after;
    }
    if (after < text.size() && text[after] == '%') {
        number.percent = true;
    } else {
        for (const char* unit : {"ms", "kb", "мс", "кб"}) {
            if (StartsWith(text, after, unit)) {
                number.unit = true;
            }
        }
    }
    return number;
}

// every number in the text with its position
std::vector<Number> FindNumbers(const std::string& lower, bool comma_decimal) {
    std::vector<Number> found;
    std::size_t line = 0;
    for (std::size_t i = 0; i < lower.size();) {
        if (lower[i] == '\n') {
            ++line;
        }
        if (!IsDigit(lower[i])) {
            ++i;
            continue;
        }
        Number number = ReadNumber(lower, i, comma_decimal);
        number.line = line;
        const bool part_of_name = i > 0 && IsAsciiWord(lower[i - 1]);
        if (!part_of_name) {
            found.push_back(number);
        }
        i = number.end;
    }
    return found;
}

std::vector<std::string> SplitLines(const std::string& text) {
    std::vector<std::string> lines(1);
    for (char c : text) {
        if (c == '\n') {
            lines.emplace_back();
        } else {
            lines.back() += c;
        }
    }
    return lines;
}

struct Alias {
    int kind;
    const char* text;
};

const Alias kClassifierAliases[] = {
    {static_cast<int>(ClassifierKind::kKnn), "k-nn"},
    {static_cast<int>(ClassifierKind::kKnn), "knn"},
    {static_cast<int>(ClassifierKind::kKnn), "nearest neighbo"},
    {static_cast<int>(ClassifierKind::kKnn), "найближчих сусід"},
    {static_cast<int>(ClassifierKind::kNearestCentroid), "centroid"},
    {static_cast<int>(ClassifierKind::kNearestCentroid), "центроїд"},
    {static_cast<int>(ClassifierKind::kNaiveBayes), "bayes"},
    {static_cast<int>(ClassifierKind::kNaiveBayes), "баєс"},
    {static_cast<int>(ClassifierKind::kNaiveBayes), "байєс"},
    {static_cast<int>(ClassifierKind::kSoftmax), "softmax"},
    {static_cast<int>(ClassifierKind::kSoftmax), "софтмакс"},
    {static_cast<int>(ClassifierKind::kSvm), "svm"},
    {static_cast<int>(ClassifierKind::kSvm), "опорних вектор"},
    {static_cast<int>(ClassifierKind::kDecisionTree), "decision tree"},
    {static_cast<int>(ClassifierKind::kDecisionTree), "дерево рішень"},
    {static_cast<int>(ClassifierKind::kDecisionTree), "дерева рішень"},
    {static_cast<int>(ClassifierKind::kRandomForest), "random forest"},
    {static_cast<int>(ClassifierKind::kRandomForest), "випадковий ліс"},
    {static_cast<int>(ClassifierKind::kRandomForest), "випадкового лісу"},
    {static_cast<int>(ClassifierKind::kMlp), "mlp"},
    {static_cast<int>(ClassifierKind::kMlp), "perceptron"},
    {static_cast<int>(ClassifierKind::kMlp), "перцептрон"},
    {static_cast<int>(ClassifierKind::kCnn), "cnn"},
    {static_cast<int>(ClassifierKind::kCnn), "convolutional"},
    {static_cast<int>(ClassifierKind::kCnn), "згортков"},
};

const Alias kFeatureAliases[] = {
    {static_cast<int>(FeatureKind::kRawPixels), "raw pixel"},
    {static_cast<int>(FeatureKind::kRawPixels), "сирі піксел"},
    {static_cast<int>(FeatureKind::kRawPixels), "сирих піксел"},
    {static_cast<int>(FeatureKind::kHog), "hog"},
    {static_cast<int>(FeatureKind::kColorHistogram), "colour histogram"},
    {static_cast<int>(FeatureKind::kColorHistogram), "color histogram"},
    {static_cast<int>(FeatureKind::kColorHistogram), "гістограм кол"},
    {static_cast<int>(FeatureKind::kColorHistogram), "гістограма кол"},
    {static_cast<int>(FeatureKind::kPca), "pca"},
    {static_cast<int>(FeatureKind::kPca), "головних компонент"},
};

std::size_t FindWord(const std::string& lower, const std::string& word, std::size_t from) {
    for (std::size_t at = lower.find(word, from); at != std::string::npos;
         at = lower.find(word, at + 1)) {
        const bool clear_before = at == 0 || !IsAsciiWord(lower[at - 1]);
        const std::size_t end = at + word.size();
        const bool ascii_tail = IsAsciiWord(word.back());
        const bool clear_after = !ascii_tail || end >= lower.size() || !IsAsciiWord(lower[end]) ||
                                 lower[end] == 's';
        if (clear_before && clear_after) {
            return at;
        }
    }
    return std::string::npos;
}

template <std::size_t N>
std::vector<int> Mentioned(const std::string& lower, const Alias (&aliases)[N]) {
    std::vector<std::pair<std::size_t, int>> first;
    for (const Alias& alias : aliases) {
        const std::size_t at = FindWord(lower, alias.text, 0);
        if (at == std::string::npos) {
            continue;
        }
        auto existing = std::find_if(first.begin(), first.end(),
                                     [&](const auto& entry) { return entry.second == alias.kind; });
        if (existing == first.end()) {
            first.emplace_back(at, alias.kind);
        } else {
            existing->first = std::min(existing->first, at);
        }
    }
    std::sort(first.begin(), first.end());
    std::vector<int> kinds;
    for (const auto& entry : first) {
        kinds.push_back(entry.second);
    }
    return kinds;
}

constexpr std::size_t kValueWindow = 28;

// "k = 5" style advice for a known parameter
bool FindSuggestion(const std::string& lower, const SweepAxis& axis, Number* value) {
    for (const char* alias : axis.aliases) {
        const std::string word = alias;
        for (std::size_t at = FindWord(lower, word, 0); at != std::string::npos;
             at = FindWord(lower, word, at + 1)) {
            const std::size_t start = at + word.size();
            for (std::size_t i = start; i < lower.size() && i < start + kValueWindow; ++i) {
                if (lower[i] == '\n' || lower[i] == ';' ||
                    (lower[i] == '.' && (i + 1 >= lower.size() || !IsDigit(lower[i + 1])))) {
                    break;
                }
                if (!IsDigit(lower[i])) {
                    continue;
                }
                if (i > 0 && IsAsciiWord(lower[i - 1])) {
                    break;
                }
                const Number number = ReadNumber(lower, i, true);
                const float candidate = static_cast<float>(number.value);
                if (!number.percent && !number.unit && candidate >= axis.minimum &&
                    candidate <= axis.maximum) {
                    *value = number;
                    return true;
                }
                break;
            }
        }
    }
    return false;
}

}

std::size_t AnswerCheck::Confirmed() const {
    return static_cast<std::size_t>(
        std::count_if(numbers.begin(), numbers.end(),
                      [](const CheckedNumber& number) { return number.confirmed; }));
}

std::string LowerUtf8(const std::string& text) {
    std::string lower = text;
    for (std::size_t i = 0; i < lower.size(); ++i) {
        const auto byte = static_cast<unsigned char>(lower[i]);
        if (byte >= 'A' && byte <= 'Z') {
            lower[i] = static_cast<char>(byte + 32);
            continue;
        }
        if (i + 1 >= lower.size()) {
            break;
        }
        const auto next = static_cast<unsigned char>(lower[i + 1]);
        if (byte == 0xD0 && next >= 0x90 && next <= 0x9F) {
            lower[i + 1] = static_cast<char>(next + 0x20);
            ++i;
        } else if (byte == 0xD0 && next >= 0xA0 && next <= 0xAF) {
            lower[i] = static_cast<char>(0xD1);
            lower[i + 1] = static_cast<char>(next - 0x20);
            ++i;
        } else if (byte == 0xD0 && next >= 0x80 && next <= 0x8F) {
            lower[i] = static_cast<char>(0xD1);
            lower[i + 1] = static_cast<char>(next + 0x10);
            ++i;
        } else if (byte == 0xD2 && next == 0x90) {
            lower[i + 1] = static_cast<char>(0x91);
            ++i;
        } else if (byte >= 0xC0) {
            ++i;
        }
    }
    return lower;
}

// Chinese, Russian or Latin letters inside a Ukrainian answer
std::string MixedLanguage(const std::string& answer) {
    for (std::size_t i = 0; i < answer.size(); ++i) {
        const auto byte = static_cast<unsigned char>(answer[i]);
        if (byte >= 0xE3 && byte <= 0xE9) {
            return "Chinese characters";
        }
    }
    bool latin = false;
    bool cyrillic = false;
    for (std::size_t i = 0; i <= answer.size(); ++i) {
        const auto byte = i < answer.size() ? static_cast<unsigned char>(answer[i]) : 0;
        if (std::isalpha(byte) != 0 && byte < 0x80) {
            latin = true;
        } else if (byte >= 0xD0 && byte <= 0xD3 && i + 1 < answer.size()) {
            cyrillic = true;
            ++i;
        } else {
            if (latin && cyrillic) {
                return "a word mixing Latin and Cyrillic letters";
            }
            latin = false;
            cyrillic = false;
        }
    }

    const std::string lower = LowerUtf8(answer);
    for (const char* letter : {"ы", "э", "ъ", "ё"}) {
        if (lower.find(letter) != std::string::npos) {
            return "Russian letters";
        }
    }
    for (const char* word : {"сеть", "сети", "признак", "который", "которые", "если", "чтобы", "нужно", "можно",
                             "очень", "лучше", "сейчас", "здесь", "попробу", "также", "многомер", "временем"}) {
        const std::string w = word;
        for (std::size_t at = lower.find(w); at != std::string::npos; at = lower.find(w, at + 1)) {
            const bool starts = at == 0 || (static_cast<unsigned char>(lower[at - 1]) < 0x80 &&
                                                !std::isalnum(static_cast<unsigned char>(lower[at - 1])));
            if (starts) {
                return "Russian word \"" + w + "\"";
            }
        }
    }
    return {};
}

AnswerCheck CheckAnswer(const std::string& answer, const std::string& context,
                        ClassifierKind selected) {
    AnswerCheck check;
    const std::string lower = LowerUtf8(answer);

    for (int kind : Mentioned(lower, kClassifierAliases)) {
        check.classifiers.push_back(static_cast<ClassifierKind>(kind));
    }
    for (int kind : Mentioned(lower, kFeatureAliases)) {
        check.features.push_back(static_cast<FeatureKind>(kind));
    }

    std::vector<std::size_t> advice;
    for (const SweepAxis& axis : SweepAxes(selected)) {
        Number number;
        if (!axis.Categorical() && FindSuggestion(lower, axis, &number)) {
            check.suggestions.push_back({axis.id, static_cast<float>(number.value)});
            advice.push_back(number.begin);
        }
    }

    const std::vector<Number> facts = FindNumbers(LowerUtf8(context), false);
    const std::vector<std::string> lines = SplitLines(context);

    for (const Number& number : FindNumbers(lower, true)) {
        const bool measured_looking = number.step < 1.0 || number.percent || number.unit;
        if (!measured_looking ||
            std::find(advice.begin(), advice.end(), number.begin) != advice.end()) {
            continue;
        }

        CheckedNumber checked;
        checked.text = answer.substr(number.begin, number.end - number.begin);
        if (number.percent) {
            checked.text += '%';
        }
        checked.value = number.value;

        double closest = 0.0;
        for (const Number& fact : facts) {
            for (double candidate : {fact.value, fact.value * 100.0}) {
                if (candidate != fact.value && !number.percent) {
                    continue;
                }
                const double gap = std::abs(candidate - number.value);
                const bool rounded = gap <= 0.5 * number.step + 1e-9;
                const bool cut = candidate >= number.value && gap < number.step;
                if ((rounded || cut) && (!checked.confirmed || gap < closest)) {
                    checked.confirmed = true;
                    closest = gap;
                    checked.source = fact.line < lines.size() ? lines[fact.line] : std::string();
                }
            }
        }
        check.numbers.push_back(std::move(checked));
    }
    return check;
}

}
