#include "ic/dataset.h"
#include "ic/experiment.h"
#include "ic/preprocess.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <algorithm>
#include <atomic>
#include <numeric>
#include <random>
#include <vector>

namespace {

// Class 0 is a bright blob on the left, class 1 a bright blob on the right, both
// with enough noise that memorising individual pixels does not work.
ic::Image MakeBlob(bool left, int size, std::mt19937& rng) {
    std::uniform_int_distribution<int> noise(-25, 25);
    std::uniform_int_distribution<int> shift(-2, 2);

    ic::Image image;
    image.width = size;
    image.height = size;
    image.channels = 3;
    image.pixels.assign(static_cast<std::size_t>(size) * size * 3, 0);

    const int centre_x = (left ? size / 4 : 3 * size / 4) + shift(rng);
    const int centre_y = size / 2 + shift(rng);
    const int radius = size / 5;

    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const int dx = x - centre_x;
            const int dy = y - centre_y;
            const bool inside = dx * dx + dy * dy < radius * radius;
            const int base = inside ? 210 : 40;

            for (int c = 0; c < 3; ++c) {
                const int value = std::clamp(base + noise(rng), 0, 255);
                image.pixels[(static_cast<std::size_t>(y) * size + x) * 3 + c] =
                    static_cast<std::uint8_t>(value);
            }
        }
    }

    return image;
}

ic::Dataset MakeBlobDataset(std::size_t per_class, int size, std::mt19937& rng,
                            const ic::PreprocessSpec& spec) {
    ic::Dataset dataset;
    dataset.class_names = {"left", "right"};

    for (std::size_t i = 0; i < per_class; ++i) {
        for (int label = 0; label < 2; ++label) {
            ic::Sample sample;
            sample.image = ic::ApplyPreprocess(MakeBlob(label == 0, size, rng), spec);
            sample.label = label;
            dataset.samples.push_back(std::move(sample));
        }
    }

    return dataset;
}

}  // namespace

TEST_CASE("A trained model classifies a fresh image through the same pipeline") {
    std::mt19937 rng(404);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = false;

    const ic::Dataset dataset = MakeBlobDataset(20, 32, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.feature_kind = ic::FeatureKind::kRawPixels;
    spec.classifier_kind = ic::ClassifierKind::kKnn;
    spec.test_fraction = 0.25f;

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);

    REQUIRE(result.Ok());
    REQUIRE(result.model);
    REQUIRE(result.extractor);
    CHECK(result.evaluation.accuracy > 0.8f);

    // This is the path the image panel takes: preprocess the new image exactly as the
    // training images were, extract with the fitted extractor, then classify.
    for (int label = 0; label < 2; ++label) {
        const ic::Image fresh = MakeBlob(label == 0, 40, rng);
        const ic::Image prepared = ic::ApplyPreprocess(fresh, preprocess);
        const std::vector<float> features = result.extractor->Transform(prepared);
        const ic::Prediction prediction =
            result.model->Predict(features.data(), features.size());

        CHECK(prediction.label == label);
    }
}

TEST_CASE("A model trained on greyscale still classifies a colour image") {
    std::mt19937 rng(77);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    const ic::Dataset dataset = MakeBlobDataset(20, 32, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kNearestCentroid;

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);
    REQUIRE(result.Ok());

    const ic::Image colour = MakeBlob(true, 48, rng);
    const ic::Image prepared = ic::ApplyPreprocess(colour, preprocess);

    REQUIRE(prepared.channels == 1);

    const std::vector<float> features = result.extractor->Transform(prepared);
    CHECK(result.model->Predict(features.data(), features.size()).label == 0);
}

TEST_CASE("Preprocessing a fresh image yields the shape the model expects") {
    std::mt19937 rng(11);

    for (int size : {16, 24, 32}) {
        for (bool grayscale : {false, true}) {
            ic::PreprocessSpec preprocess;
            preprocess.size = size;
            preprocess.grayscale = grayscale;

            const ic::Image prepared =
                ic::ApplyPreprocess(MakeBlob(true, 50, rng), preprocess);

            CHECK(prepared.width == size);
            CHECK(prepared.height == size);
            CHECK(prepared.channels == preprocess.Channels());
            CHECK(prepared.pixels.size() ==
                  static_cast<std::size_t>(preprocess.FeatureCount()));
        }
    }
}

TEST_CASE("The CNN classifies a fresh image through the same pipeline") {
    std::mt19937 rng(909);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    const ic::Dataset dataset = MakeBlobDataset(16, 32, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kCnn;
    spec.cnn.epochs = 12;
    spec.cnn.filters_first = 4;
    spec.cnn.filters_second = 6;
    spec.cnn.learning_rate = 0.05f;

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);

    REQUIRE(result.Ok());
    REQUIRE(result.model);

    const ic::Image fresh = MakeBlob(false, 40, rng);
    const ic::Image prepared = ic::ApplyPreprocess(fresh, preprocess);
    const std::vector<float> features = result.extractor->Transform(prepared);

    const ic::Prediction prediction = result.model->Predict(features.data(), features.size());
    CHECK(prediction.scores.size() == 2);
}

TEST_CASE("A benchmark runs every combination and fills the bar exactly once") {
    std::mt19937 rng(9);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    const ic::Dataset dataset = MakeBlobDataset(12, 24, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.test_fraction = 0.25f;
    spec.cnn.epochs = 1;
    spec.mlp.epochs = 3;
    spec.softmax.epochs = 3;
    spec.svm.epochs = 3;
    spec.forest.tree_count = 3;

    std::atomic<bool> cancelled{false};
    std::atomic<float> progress{0.0f};
    ic::TrainingContext context;
    context.cancelled = &cancelled;
    context.progress = &progress;

    const std::vector<ic::BenchmarkRow> rows = ic::RunBenchmark(dataset, preprocess, spec, context);

    // 8 classifiers on 4 representations, plus the CNN on raw pixels alone.
    CHECK(rows.size() == 33);
    CHECK(progress.load() == 1.0f);
}

TEST_CASE("A benchmark stopped before it starts returns no rows") {
    std::mt19937 rng(10);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;

    const ic::Dataset dataset = MakeBlobDataset(6, 24, rng, preprocess);

    std::atomic<bool> cancelled{true};
    ic::TrainingContext context;
    context.cancelled = &cancelled;

    CHECK(ic::RunBenchmark(dataset, preprocess, ic::ExperimentSpec{}, context).empty());
}

TEST_CASE("A run records the prediction for every test row") {
    std::mt19937 rng(5);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    const ic::Dataset dataset = MakeBlobDataset(20, 24, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    spec.fixed_test_from = 30;

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);
    REQUIRE(result.Ok());
    REQUIRE(result.tested_rows.size() == dataset.samples.size() - 30);
    REQUIRE(result.tested_predicted.size() == result.tested_rows.size());

    std::size_t correct = 0;
    for (std::size_t i = 0; i < result.tested_rows.size(); ++i) {
        CHECK(result.tested_rows[i] >= 30);
        if (result.tested_predicted[i] == dataset.samples[result.tested_rows[i]].label) {
            ++correct;
        }
    }
    CHECK(static_cast<float>(correct) / static_cast<float>(result.tested_rows.size()) ==
          result.evaluation.accuracy);
}

TEST_CASE("The model seed changes a network's starting weights") {
    std::mt19937 rng(6);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    const ic::Dataset dataset = MakeBlobDataset(20, 24, rng, preprocess);

    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kMlp;
    spec.mlp.epochs = 1;

    const ic::ExperimentResult first = ic::RunExperiment(dataset, preprocess, spec);
    const ic::ExperimentResult again = ic::RunExperiment(dataset, preprocess, spec);
    spec.mlp.seed = 2;
    const ic::ExperimentResult other = ic::RunExperiment(dataset, preprocess, spec);
    REQUIRE(first.Ok());
    REQUIRE(other.Ok());

    const std::vector<float> input = first.extractor->Transform(dataset.samples[0].image);
    const auto scores = [&input](const ic::ExperimentResult& result) {
        return result.model->Predict(input.data(), input.size()).scores;
    };
    CHECK(scores(first) == scores(again));
    CHECK(scores(first) != scores(other));
}
