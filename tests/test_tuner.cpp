#include "ic/tuner.h"

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <random>
#include <set>
#include <string>

namespace {

// Two classes of 8x8 grey images told apart by which half is bright, with noise; easy
// enough that every trial finishes in milliseconds.
ic::Dataset MakeHalves(std::size_t per_class) {
    ic::Dataset dataset;
    dataset.class_names = {"left", "right"};
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> noise(0, 60);

    for (std::size_t i = 0; i < per_class * 2; ++i) {
        ic::Sample sample;
        sample.label = static_cast<int>(i % 2);
        sample.image.width = 8;
        sample.image.height = 8;
        sample.image.channels = 1;
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const bool bright = sample.label == 0 ? x < 4 : x >= 4;
                sample.image.pixels.push_back(
                    static_cast<std::uint8_t>((bright ? 170 : 40) + noise(rng)));
            }
        }
        dataset.samples.push_back(std::move(sample));
    }
    return dataset;
}

}  // namespace

TEST_CASE("Draws vary the searched parameters and are reproducible") {
    ic::ExperimentSpec base;
    base.classifier_kind = ic::ClassifierKind::kMlp;

    std::set<std::string> seen;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        std::string description;
        ic::DrawParameters(base, seed, &description);
        seen.insert(description);
    }
    CHECK(seen.size() > 10);

    std::string first;
    std::string again;
    ic::DrawParameters(base, 42, &first);
    ic::DrawParameters(base, 42, &again);
    CHECK(first == again);
}

TEST_CASE("Learning rates stay inside their log-scale range") {
    ic::ExperimentSpec base;
    base.classifier_kind = ic::ClassifierKind::kSoftmax;
    for (std::uint32_t seed = 1; seed <= 200; ++seed) {
        const ic::ExperimentSpec drawn = ic::DrawParameters(base, seed, nullptr);
        CHECK(drawn.softmax.learning_rate >= 0.1f * 0.999f);
        CHECK(drawn.softmax.learning_rate <= 10.0f * 1.001f);
    }
}

TEST_CASE("The search starts from the defaults and keeps the best trial") {
    const ic::Dataset dataset = MakeHalves(20);
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;

    ic::TuneSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kKnn;
    spec.max_trials = 6;
    spec.budget_seconds = 60.0;

    int calls = 0;
    const ic::TuneResult result =
        ic::Tune(dataset, preprocess, spec, {}, [&](const ic::TuneTrial&) { ++calls; });

    REQUIRE(result.Ok());
    REQUIRE(result.trials.size() == 6);
    CHECK(calls == 6);
    CHECK(result.trials[0].description.rfind("defaults", 0) == 0);
    for (const ic::TuneTrial& trial : result.trials) {
        CHECK(trial.validation_accuracy <=
              result.trials[static_cast<std::size_t>(result.best)].validation_accuracy);
    }
    CHECK(result.Gain() >= 0.0f);
}

TEST_CASE("The search ignores a fixed test set and scores on validation only") {
    // Rows from index 20 on are marked as a test set in the base spec. The search must
    // not use that split: it draws its own validation part from the data it is given,
    // so the number of rows it validates on follows the validation fraction.
    const ic::Dataset dataset = MakeHalves(20);
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;

    ic::TuneSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    spec.base.fixed_test_from = 20;
    spec.base.fold_count = 5;
    spec.max_trials = 1;
    spec.validation_fraction = 0.25f;

    const ic::TuneResult result = ic::Tune(dataset, preprocess, spec);
    REQUIRE(result.Ok());
    CHECK(result.trials[0].spec.fixed_test_from == 0);
    CHECK(result.trials[0].spec.fold_count == 0);
    CHECK(result.trials[0].spec.test_fraction == 0.25f);
}

TEST_CASE("A small search space is covered once and then the search stops") {
    // Nearest centroid has three settings (one per metric). The defaults are one of
    // them, so two fresh trials cover the space; repeating any would waste the budget.
    const ic::Dataset dataset = MakeHalves(10);
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;

    ic::TuneSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    spec.budget_seconds = 60.0;

    const ic::TuneResult result = ic::Tune(dataset, preprocess, spec);
    REQUIRE(result.Ok());
    CHECK(result.exhausted);
    CHECK(result.trials.size() == 3);

    std::set<std::string> descriptions;
    for (std::size_t i = 1; i < result.trials.size(); ++i) {
        descriptions.insert(result.trials[i].description);
    }
    CHECK(descriptions.size() == result.trials.size() - 1);
}

TEST_CASE("A cancelled search stops without running trials") {
    const ic::Dataset dataset = MakeHalves(10);
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;

    std::atomic<bool> cancel{true};
    ic::TrainingContext context;
    context.cancelled = &cancel;

    ic::TuneSpec spec;
    const ic::TuneResult result = ic::Tune(dataset, preprocess, spec, context);
    CHECK(result.trials.empty());
    CHECK_FALSE(result.Ok());
}
