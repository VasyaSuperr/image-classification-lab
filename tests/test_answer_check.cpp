#include "ic/answer_check.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <string>

namespace {

// The shape of what the assistant is really sent: a selection, a last run and the
// conclusions of a benchmark.
const char* kContext =
    "Dataset: mnist, 5000 images, 10 classes, resized to 28x28 grey.\n"
    "SELECTED ON SCREEN: classifier k-NN, features HOG. Parameters now set: k=3, Euclidean.\n"
    "Last run: k-NN on HOG, accuracy 94.3999%, macro F1 0.943, 5-fold, training 0.82 s, "
    "prediction 412.5 ms for 1000 images, model 6328 KB.\n"
    "MOST ACCURATE: HOG + MLP, 96.2%.\n"
    "FASTEST TO CLASSIFY: HOG + Nearest centroid, 0.004 ms per image, 88.1%.\n";

const ic::CheckedNumber* Find(const ic::AnswerCheck& check, const std::string& text) {
    for (const ic::CheckedNumber& number : check.numbers) {
        if (number.text == text) {
            return &number;
        }
    }
    return nullptr;
}

}  // namespace

TEST_CASE("Figures copied from the context are found with the line they came from") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "The most accurate is HOG + MLP at 96.2%. k-NN reached 94.4% in 0.82 s.", kContext,
        ic::ClassifierKind::kKnn);

    REQUIRE(check.numbers.size() == 3);
    CHECK(check.Confirmed() == 3);
    const ic::CheckedNumber* best = Find(check, "96.2%");
    REQUIRE(best != nullptr);
    CHECK(best->source.find("MOST ACCURATE") != std::string::npos);
    // Rounded to the precision the answer used: 94.3999 reads as 94.4.
    REQUIRE(Find(check, "94.4%") != nullptr);
    CHECK(Find(check, "94.4%")->confirmed);
}

TEST_CASE("A figure the program never measured is flagged") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "CNN would reach 99.1% here, well above the 96.2% of the MLP.", kContext,
        ic::ClassifierKind::kKnn);

    REQUIRE(check.numbers.size() == 2);
    CHECK(check.Confirmed() == 1);
    CHECK(check.Unconfirmed() == 1);
    REQUIRE(Find(check, "99.1%") != nullptr);
    CHECK(!Find(check, "99.1%")->confirmed);
    CHECK(Find(check, "99.1%")->source.empty());
}

TEST_CASE("Counts, list markers and names with digits are not treated as results") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "1. Use 5 folds.\n2. Macro F1 and L2 matter on CIFAR-10 with qwen2.5.", kContext,
        ic::ClassifierKind::kKnn);
    CHECK(check.numbers.empty());
}

TEST_CASE("A fraction restated as a percentage and a decimal comma both count as copies") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "Точність 94,4%, а macro F1 становить 94.3%.", kContext, ic::ClassifierKind::kKnn);
    REQUIRE(check.numbers.size() == 2);
    CHECK(check.Confirmed() == 2);
    CHECK(check.numbers[0].value == Catch::Approx(94.4));
}

TEST_CASE("Algorithms and representations are recognised in both languages") {
    const ic::AnswerCheck english = ic::CheckAnswer(
        "The MLP on HOG beats k-NN; a Random Forest was not measured.", kContext,
        ic::ClassifierKind::kKnn);
    REQUIRE(english.classifiers.size() == 3);
    CHECK(english.classifiers[0] == ic::ClassifierKind::kMlp);
    CHECK(english.classifiers[1] == ic::ClassifierKind::kKnn);
    CHECK(english.classifiers[2] == ic::ClassifierKind::kRandomForest);
    REQUIRE(english.features.size() == 1);
    CHECK(english.features[0] == ic::FeatureKind::kHog);

    const ic::AnswerCheck ukrainian = ic::CheckAnswer(
        "Згорткова мережа точніша за Наївний Баєс на сирих пікселях.", kContext,
        ic::ClassifierKind::kKnn);
    REQUIRE(ukrainian.classifiers.size() == 2);
    CHECK(ukrainian.classifiers[0] == ic::ClassifierKind::kCnn);
    CHECK(ukrainian.classifiers[1] == ic::ClassifierKind::kNaiveBayes);
    REQUIRE(ukrainian.features.size() == 1);
    CHECK(ukrainian.features[0] == ic::FeatureKind::kRawPixels);
}

TEST_CASE("An advised setting is read as advice, not as a figure") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "k-NN reached 94.4%. Try Neighbours (k) = 7 to smooth the decision.", kContext,
        ic::ClassifierKind::kKnn);

    REQUIRE(check.suggestions.size() == 1);
    CHECK(check.suggestions[0].parameter == "knn.k");
    CHECK(check.suggestions[0].value == 7.0f);
    // Only the accuracy is a figure to look up.
    REQUIRE(check.numbers.size() == 1);
    CHECK(check.numbers[0].text == "94.4%");
}

TEST_CASE("Advice is read against the selected classifier and its limits") {
    // The same sentence means a different control under another classifier.
    const std::string answer = "Set Learning rate = 0.01 and Epochs = 30.";
    const ic::AnswerCheck mlp = ic::CheckAnswer(answer, kContext, ic::ClassifierKind::kMlp);
    REQUIRE(mlp.suggestions.size() == 2);
    CHECK(mlp.suggestions[0].parameter == "mlp.lr");
    CHECK(mlp.suggestions[0].value == Catch::Approx(0.01f));
    CHECK(mlp.suggestions[1].parameter == "mlp.epochs");
    CHECK(mlp.suggestions[1].value == 30.0f);

    CHECK(ic::CheckAnswer(answer, kContext, ic::ClassifierKind::kKnn).suggestions.empty());

    // k = 400 cannot be set on a control that stops at 25, so it cannot be measured.
    CHECK(ic::CheckAnswer("Use k = 400.", kContext, ic::ClassifierKind::kKnn)
              .suggestions.empty());
    // A result quoted after the name is not a setting.
    CHECK(ic::CheckAnswer("With these neighbours it gets 94.4%.", kContext,
                          ic::ClassifierKind::kKnn)
              .suggestions.empty());
}

TEST_CASE("Advice in Ukrainian is read too") {
    const ic::AnswerCheck check = ic::CheckAnswer(
        "Спробуйте збільшити кількість сусідів до 9.", kContext, ic::ClassifierKind::kKnn);
    REQUIRE(check.suggestions.size() == 1);
    CHECK(check.suggestions[0].value == 9.0f);
}

TEST_CASE("Answers the local model really gave are read as intended") {
    // qwen2.5:7b, asked for one change "as name = value". It took the name from the
    // line of current settings (layers=64) rather than from the label on screen.
    const ic::AnswerCheck layers = ic::CheckAnswer(
        "Спробуйте змінити параметр:\n\nLayers = 128\n\nЦе збільшить кількість нейронів.",
        kContext, ic::ClassifierKind::kMlp);
    REQUIRE(layers.suggestions.size() == 1);
    CHECK(layers.suggestions[0].parameter == "mlp.hidden");
    CHECK(layers.suggestions[0].value == 128.0f);

    const ic::AnswerCheck bare =
        ic::CheckAnswer("Neighbours (k) = 5", kContext, ic::ClassifierKind::kKnn);
    REQUIRE(bare.suggestions.size() == 1);
    CHECK(bare.suggestions[0].value == 5.0f);
    CHECK(bare.numbers.empty());

    // Told to copy the label from the reference, it keeps the quotes around it.
    const ic::AnswerCheck quoted =
        ic::CheckAnswer("Параметр \"Neighbours (k)\" = 5", kContext, ic::ClassifierKind::kKnn);
    REQUIRE(quoted.suggestions.size() == 1);
    CHECK(quoted.suggestions[0].parameter == "knn.k");
    CHECK(quoted.suggestions[0].value == 5.0f);
}

TEST_CASE("Lower-casing covers ASCII and Ukrainian letters and keeps the length") {
    const std::string text = "K-NN Наївний БАЄС ҐІЇ 94%";
    const std::string lower = ic::LowerUtf8(text);
    CHECK(lower == "k-nn наївний баєс ґії 94%");
    CHECK(lower.size() == text.size());
}

TEST_CASE("Answers that drift out of Ukrainian are caught") {
    // Real answers of qwen2.5:7b to the prepared questions.
    CHECK(ic::MixedLanguage("Вона визначає k най相似的句子：k-NN 简单来说就是") == "Chinese characters");
    CHECK(ic::MixedLanguage("це нейронна мережа, яка має кілька скрытых шарів") == "Russian letters");
    CHECK(ic::MixedLanguage("MLP працює так: сеть отримує зображення") == "Russian word \"сеть\"");
    CHECK(ic::MixedLanguage("Попробуйте змінити параметр") == "Russian word \"попробу\"");
    CHECK(ic::MixedLanguage("Спробуйте збільшити кількість сусідів, зміnv k=5.") ==
          "a word mixing Latin and Cyrillic letters");
    CHECK(ic::MixedLanguage("Краще використовувати CNN зRAW пікселями") == "a word mixing Latin and Cyrillic letters");
    // Names and hyphenated terms written next to Ukrainian are fine.
    CHECK(ic::MixedLanguage("k-NN на HOG-ознаках і Raw pixels, MLP.").empty());

    CHECK(ic::MixedLanguage("Краще використовувати CNN з raw пікселями, точність 67.4%.").empty());
    CHECK(ic::MixedLanguage("Параметр \"Neighbours (k)\" = 5").empty());
    CHECK(ic::MixedLanguage("Спробуйте змінити кількість сусідів; мережа вчиться на ознаках HOG.").empty());
}
