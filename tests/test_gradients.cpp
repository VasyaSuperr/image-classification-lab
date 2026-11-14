#include "ic/mlp.h"
#include "ic/naive_bayes.h"
#include "ic/softmax.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace {

// A small random problem: big enough that a wrong gradient shows up, small enough
// that the numerical check stays fast.
ic::FeatureMatrix MakeRandomProblem(std::size_t rows, std::size_t columns,
                                    std::size_t class_count) {
    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.data.resize(rows * columns);
    matrix.labels.resize(rows);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t c = 0; c < columns; ++c) {
            matrix.data[i * columns + c] = values(rng);
        }
        matrix.labels[i] = static_cast<int>(i % class_count);
    }
    return matrix;
}

std::vector<std::size_t> AllRows(const ic::FeatureMatrix& matrix) {
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

}  // namespace

TEST_CASE("Softmax analytic weight gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(12, 5, 3);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::SoftmaxParams params;
    params.l2 = 0.01f;
    ic::SoftmaxClassifier model(params);
    model.Initialise(matrix.columns, 3);

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> spread(-0.5f, 0.5f);
    for (float& weight : model.MutableWeights()) {
        weight = spread(rng);
    }
    for (float& bias : model.MutableBias()) {
        bias = spread(rng);
    }

    std::vector<float> weight_gradient;
    std::vector<float> bias_gradient;
    model.LossAndGradient(matrix, rows, weight_gradient, bias_gradient);

    const float epsilon = 1e-3f;
    std::vector<float> ignored_w;
    std::vector<float> ignored_b;

    for (std::size_t i = 0; i < model.MutableWeights().size(); i += 3) {
        const float original = model.MutableWeights()[i];

        model.MutableWeights()[i] = original + epsilon;
        const float plus = model.LossAndGradient(matrix, rows, ignored_w, ignored_b);

        model.MutableWeights()[i] = original - epsilon;
        const float minus = model.LossAndGradient(matrix, rows, ignored_w, ignored_b);

        model.MutableWeights()[i] = original;

        const float numerical = (plus - minus) / (2.0f * epsilon);
        CHECK(weight_gradient[i] == Catch::Approx(numerical).margin(1e-3f));
    }
}

TEST_CASE("Softmax analytic bias gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(10, 4, 3);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::SoftmaxClassifier model;
    model.Initialise(matrix.columns, 3);

    std::vector<float> weight_gradient;
    std::vector<float> bias_gradient;
    model.LossAndGradient(matrix, rows, weight_gradient, bias_gradient);

    const float epsilon = 1e-3f;
    std::vector<float> ignored_w;
    std::vector<float> ignored_b;

    for (std::size_t i = 0; i < model.MutableBias().size(); ++i) {
        const float original = model.MutableBias()[i];

        model.MutableBias()[i] = original + epsilon;
        const float plus = model.LossAndGradient(matrix, rows, ignored_w, ignored_b);

        model.MutableBias()[i] = original - epsilon;
        const float minus = model.LossAndGradient(matrix, rows, ignored_w, ignored_b);

        model.MutableBias()[i] = original;

        const float numerical = (plus - minus) / (2.0f * epsilon);
        CHECK(bias_gradient[i] == Catch::Approx(numerical).margin(1e-3f));
    }
}

TEST_CASE("MLP analytic gradients match numerical ones with tanh") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(8, 4, 3);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::MlpParams params;
    params.hidden_layers = {5, 4};
    // tanh is used for the check because ReLU is not differentiable at zero and a
    // numerical probe that straddles the kink reports a gradient that is simply wrong.
    params.activation = ic::Activation::kTanh;
    params.l2 = 0.01f;

    ic::MlpClassifier model(params);
    model.Build(matrix.columns, 3);

    std::vector<ic::MlpClassifier::Layer> gradients;
    model.LossAndGradient(matrix, rows, gradients);

    const float epsilon = 1e-3f;
    std::vector<ic::MlpClassifier::Layer> ignored;

    for (std::size_t layer = 0; layer < model.MutableLayers().size(); ++layer) {
        std::vector<float>& weights = model.MutableLayers()[layer].weights;

        for (std::size_t i = 0; i < weights.size(); i += 7) {
            const float original = weights[i];

            weights[i] = original + epsilon;
            const float plus = model.LossAndGradient(matrix, rows, ignored);

            weights[i] = original - epsilon;
            const float minus = model.LossAndGradient(matrix, rows, ignored);

            weights[i] = original;

            const float numerical = (plus - minus) / (2.0f * epsilon);
            CHECK(gradients[layer].weights[i] == Catch::Approx(numerical).margin(2e-3f));
        }
    }
}

TEST_CASE("MLP bias gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(8, 3, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::MlpParams params;
    params.hidden_layers = {4};
    params.activation = ic::Activation::kTanh;

    ic::MlpClassifier model(params);
    model.Build(matrix.columns, 2);

    std::vector<ic::MlpClassifier::Layer> gradients;
    model.LossAndGradient(matrix, rows, gradients);

    const float epsilon = 1e-3f;
    std::vector<ic::MlpClassifier::Layer> ignored;

    for (std::size_t layer = 0; layer < model.MutableLayers().size(); ++layer) {
        std::vector<float>& bias = model.MutableLayers()[layer].bias;

        for (std::size_t i = 0; i < bias.size(); ++i) {
            const float original = bias[i];

            bias[i] = original + epsilon;
            const float plus = model.LossAndGradient(matrix, rows, ignored);

            bias[i] = original - epsilon;
            const float minus = model.LossAndGradient(matrix, rows, ignored);

            bias[i] = original;

            const float numerical = (plus - minus) / (2.0f * epsilon);
            CHECK(gradients[layer].bias[i] == Catch::Approx(numerical).margin(2e-3f));
        }
    }
}

TEST_CASE("Softmax probabilities are normalised and order preserving") {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    ic::SoftmaxInPlace(logits);

    CHECK(logits[0] + logits[1] + logits[2] == Catch::Approx(1.0f));
    CHECK(logits[1] > logits[2]);
    CHECK(logits[2] > logits[0]);
}

TEST_CASE("Softmax does not overflow on large logits") {
    std::vector<float> logits = {1000.0f, 1001.0f};
    ic::SoftmaxInPlace(logits);

    CHECK(std::isfinite(logits[0]));
    CHECK(logits[0] + logits[1] == Catch::Approx(1.0f));
}

TEST_CASE("Softmax training drives the loss down") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(40, 6, 3);

    ic::SoftmaxParams params;
    params.epochs = 40;
    params.learning_rate = 0.3f;

    ic::SoftmaxClassifier model(params);
    model.Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    const std::vector<float>& history = model.LossHistory();
    REQUIRE(history.size() == 40);
    CHECK(history.back() < history.front());
}

TEST_CASE("MLP separates a problem that no linear model can") {
    // XOR: the classic case where a linear boundary cannot work.
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = 4;
    matrix.data = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    matrix.labels = {0, 1, 1, 0};

    ic::MlpParams params;
    params.hidden_layers = {8};
    params.activation = ic::Activation::kTanh;
    params.epochs = 800;
    params.learning_rate = 0.5f;
    params.batch_size = 4;
    params.l2 = 0.0f;

    ic::MlpClassifier model(params);
    model.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        CHECK(model.Predict(matrix.Row(row), 2).label == matrix.labels[row]);
    }
}

TEST_CASE("Naive Bayes separates two well-spaced classes") {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = 6;
    matrix.data = {0.0f, 0.0f, 0.1f, 0.2f, 0.2f, 0.0f,
                   5.0f, 5.0f, 5.1f, 4.9f, 4.8f, 5.2f};
    matrix.labels = {0, 0, 0, 1, 1, 1};

    ic::NaiveBayesClassifier model;
    model.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> near_zero = {0.1f, 0.1f};
    const std::vector<float> near_five = {5.0f, 5.0f};

    CHECK(model.Predict(near_zero.data(), 2).label == 0);
    CHECK(model.Predict(near_five.data(), 2).label == 1);
}

TEST_CASE("Naive Bayes survives a feature that is constant within a class") {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = 4;
    matrix.data = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 9.0f, 1.0f, 9.0f};
    matrix.labels = {0, 0, 1, 1};

    ic::NaiveBayesClassifier model;
    model.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> query = {1.0f, 0.0f};
    const ic::Prediction prediction = model.Predict(query.data(), 2);

    CHECK(prediction.label == 0);
    CHECK(std::isfinite(prediction.scores[0]));
    CHECK(std::isfinite(prediction.scores[1]));
}

TEST_CASE("Training reports one epoch update per epoch and can be cancelled") {
    const ic::FeatureMatrix matrix = MakeRandomProblem(20, 4, 2);

    ic::SoftmaxParams params;
    params.epochs = 10;

    int updates = 0;
    ic::TrainingContext context;
    context.on_epoch = [&updates](const ic::EpochUpdate&) { ++updates; };

    ic::SoftmaxClassifier model(params);
    model.Fit(matrix, AllRows(matrix), 2, context);

    CHECK(updates == 10);

    std::atomic<bool> cancelled{true};
    ic::TrainingContext cancelling;
    cancelling.cancelled = &cancelled;

    ic::SoftmaxClassifier interrupted(params);
    interrupted.Fit(matrix, AllRows(matrix), 2, cancelling);

    CHECK(interrupted.LossHistory().empty());
}
