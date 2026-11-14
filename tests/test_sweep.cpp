#include "ic/sweep.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <random>
#include <string>

namespace {

// Two classes of 8x8 grey images told apart by which half is bright, with noise; easy
// enough that every value finishes in milliseconds.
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

ic::PreprocessSpec Preprocess() {
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;
    return preprocess;
}

}  // namespace

TEST_CASE("Every sweep axis reads and writes the parameter it names") {
    for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
        for (const ic::SweepAxis& axis : ic::SweepAxes(kind)) {
            INFO(axis.id);
            REQUIRE(!axis.values.empty());
            ic::ExperimentSpec spec;
            spec.classifier_kind = kind;
            for (float value : axis.values) {
                REQUIRE(ic::SetParameter(spec, axis.id, value));
                float back = -1.0f;
                REQUIRE(ic::GetParameter(spec, axis.id, &back));
                CHECK(back == Catch::Approx(value));
                // Every value on the grid can be set by hand on the same control.
                CHECK(value >= axis.minimum);
                CHECK(value <= axis.maximum);
            }
        }
    }

    ic::ExperimentSpec spec;
    CHECK(!ic::SetParameter(spec, "no.such", 1.0f));
    CHECK(!ic::GetParameter(spec, "no.such", nullptr));
}

TEST_CASE("Setting one parameter leaves the others alone") {
    ic::ExperimentSpec spec;
    spec.mlp.hidden_layers = {64, 32};
    REQUIRE(ic::SetParameter(spec, "mlp.hidden", 128.0f));
    CHECK(spec.mlp.hidden_layers == std::vector<int>{128, 32});

    REQUIRE(ic::SetParameter(spec, "cnn.filters", 8.0f));
    CHECK(spec.cnn.filters_first == 8);
    CHECK(spec.cnn.filters_second == 16);
    CHECK(spec.cnn.epochs == ic::CnnParams().epochs);
}

TEST_CASE("A choice is shown by name and a number by value") {
    const std::vector<ic::SweepAxis> axes = ic::SweepAxes(ic::ClassifierKind::kKnn);
    REQUIRE(axes.size() == 2);
    CHECK(ic::FormatValue(axes[0], 7.0f) == "7");
    CHECK(axes[1].Categorical());
    CHECK(ic::FormatValue(axes[1], 2.0f) == "Cosine");
}

TEST_CASE("A sweep measures every value once on a validation split") {
    const ic::Dataset dataset = MakeHalves(20);

    ic::SweepSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kKnn;
    // Neither a fixed test set nor folds may be used: the sweep scores on its own
    // validation part, as the search does.
    spec.base.fixed_test_from = 20;
    spec.base.fold_count = 5;
    spec.parameter = "knn.k";
    spec.values = {5.0f, 1.0f, 3.0f, 3.0f};

    int calls = 0;
    const ic::SweepResult result =
        ic::Sweep(dataset, Preprocess(), spec, {}, [&](const ic::SweepPoint&) { ++calls; });

    REQUIRE(result.Ok());
    REQUIRE(result.points.size() == 3);  // sorted, the repeated value dropped
    CHECK(calls == 3);
    CHECK(result.points[0].value == 1.0f);
    CHECK(result.points[1].value == 3.0f);
    CHECK(result.points[2].value == 5.0f);
    CHECK(result.validation_count > 0);
    CHECK(result.validation_count < dataset.samples.size());
    for (const ic::SweepPoint& point : result.points) {
        CHECK(point.error.empty());
        CHECK(point.validation_accuracy <=
              result.points[static_cast<std::size_t>(result.best)].validation_accuracy);
    }
}

TEST_CASE("A sweep is reproducible") {
    const ic::Dataset dataset = MakeHalves(20);
    ic::SweepSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kDecisionTree;
    spec.parameter = "tree.depth";
    spec.values = {1.0f, 2.0f, 4.0f};

    const ic::SweepResult first = ic::Sweep(dataset, Preprocess(), spec);
    const ic::SweepResult second = ic::Sweep(dataset, Preprocess(), spec);
    REQUIRE(first.Ok());
    REQUIRE(second.Ok());
    for (std::size_t i = 0; i < first.points.size(); ++i) {
        CHECK(first.points[i].validation_accuracy == second.points[i].validation_accuracy);
    }
    CHECK(first.best == second.best);
}

TEST_CASE("A sweep reports what it cannot do") {
    const ic::Dataset dataset = MakeHalves(10);
    ic::SweepSpec spec;
    spec.base.classifier_kind = ic::ClassifierKind::kKnn;
    spec.parameter = "knn.k";

    CHECK(!ic::Sweep(dataset, Preprocess(), spec).Ok());  // no values

    spec.values = {1.0f};
    spec.parameter = "no.such";
    CHECK(!ic::Sweep(dataset, Preprocess(), spec).Ok());

    spec.parameter = "knn.k";
    CHECK(!ic::Sweep(ic::Dataset{}, Preprocess(), spec).Ok());

    std::atomic<bool> cancelled{true};
    ic::TrainingContext context;
    context.cancelled = &cancelled;
    const ic::SweepResult stopped = ic::Sweep(dataset, Preprocess(), spec, context);
    CHECK(stopped.points.empty());
    CHECK(!stopped.Ok());
}

TEST_CASE("The noise of a validation score shrinks with the number of images") {
    // One standard error of the accuracy, in points: sqrt(0.9 * 0.1 / 200) = 2.1%.
    CHECK(ic::SweepNoisePoints(0.9f, 200) == Catch::Approx(2.12f).margin(0.01f));
    CHECK(ic::SweepNoisePoints(0.9f, 800) == Catch::Approx(1.06f).margin(0.01f));
    // Never below half a point, even on a large set or a perfect score.
    CHECK(ic::SweepNoisePoints(0.9f, 100000) == ic::kSweepMinNoisePoints);
    CHECK(ic::SweepNoisePoints(1.0f, 200) == ic::kSweepMinNoisePoints);
    CHECK(ic::SweepNoisePoints(0.5f, 0) == ic::kSweepMinNoisePoints);
}
