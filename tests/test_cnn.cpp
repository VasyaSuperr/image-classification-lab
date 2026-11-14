#include "ic/cnn.h"
#include "ic/gpu.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace {

// Tiny images so the numerical gradient check stays fast: a full forward pass runs
// once per probed weight and twice per probe.
ic::FeatureMatrix MakeImageProblem(std::size_t rows, int size, int channels,
                                   std::size_t classes) {
    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = static_cast<std::size_t>(channels) * size * size;
    matrix.data.resize(rows * matrix.columns);
    matrix.labels.resize(rows);

    std::mt19937 rng(303);
    std::uniform_real_distribution<float> values(0.0f, 1.0f);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t c = 0; c < matrix.columns; ++c) {
            matrix.data[i * matrix.columns + c] = values(rng);
        }
        matrix.labels[i] = static_cast<int>(i % classes);
    }
    return matrix;
}

std::vector<std::size_t> AllRows(const ic::FeatureMatrix& matrix) {
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

ic::CnnParams SmallParams(int size, int channels) {
    ic::CnnParams params;
    params.filters_first = 3;
    params.filters_second = 4;
    params.kernel = 3;
    // The minimal network, independent of whatever the tuned defaults are: tests that
    // want the hidden layer or momentum turn them on themselves.
    params.hidden = 0;
    params.momentum = 0.0f;
    params.input_size = size;
    params.input_channels = channels;
    params.epochs = 4;
    params.batch_size = 4;
    params.l2 = 0.01f;
    return params;
}

void CheckGradients(std::vector<float>& weights, const std::vector<float>& analytic,
                    ic::CnnClassifier& model, const ic::FeatureMatrix& matrix,
                    const std::vector<std::size_t>& rows, std::size_t stride) {
    const float epsilon = 1e-3f;
    ic::CnnClassifier::Gradients ignored;

    for (std::size_t i = 0; i < weights.size(); i += stride) {
        const float original = weights[i];

        weights[i] = original + epsilon;
        const float plus = model.LossAndGradient(matrix, rows, ignored);

        weights[i] = original - epsilon;
        const float minus = model.LossAndGradient(matrix, rows, ignored);

        weights[i] = original;

        const float numerical = (plus - minus) / (2.0f * epsilon);
        CHECK(analytic[i] == Catch::Approx(numerical).margin(3e-3f));
    }
}

}  // namespace

TEST_CASE("CNN dense layer gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeImageProblem(6, 8, 1, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnClassifier model(SmallParams(8, 1));
    model.Build(2);

    ic::CnnClassifier::Gradients gradients;
    model.LossAndGradient(matrix, rows, gradients);

    CheckGradients(model.MutableDense().weights, gradients.dense.weights, model, matrix, rows,
                   5);
}

TEST_CASE("CNN second convolution gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeImageProblem(6, 8, 1, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnClassifier model(SmallParams(8, 1));
    model.Build(2);

    ic::CnnClassifier::Gradients gradients;
    model.LossAndGradient(matrix, rows, gradients);

    CheckGradients(model.MutableSecond().weights, gradients.second.weights, model, matrix, rows,
                   7);
}

TEST_CASE("CNN first convolution gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeImageProblem(5, 8, 1, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnClassifier model(SmallParams(8, 1));
    model.Build(2);

    ic::CnnClassifier::Gradients gradients;
    model.LossAndGradient(matrix, rows, gradients);

    CheckGradients(model.MutableFirst().weights, gradients.first.weights, model, matrix, rows,
                   3);
}

TEST_CASE("CNN bias gradients match numerical ones") {
    const ic::FeatureMatrix matrix = MakeImageProblem(5, 8, 1, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnClassifier model(SmallParams(8, 1));
    model.Build(2);

    ic::CnnClassifier::Gradients gradients;
    model.LossAndGradient(matrix, rows, gradients);

    CheckGradients(model.MutableFirst().bias, gradients.first.bias, model, matrix, rows, 1);
    CheckGradients(model.MutableDense().bias, gradients.dense.bias, model, matrix, rows, 1);
}

TEST_CASE("CNN with a hidden layer has gradients that match numerical ones") {
    const ic::FeatureMatrix matrix = MakeImageProblem(5, 8, 1, 3);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnParams params = SmallParams(8, 1);
    params.hidden = 5;

    // Both paths are checked: the device one when a GPU is present, and the
    // row-at-a-time one it falls back to, which is the only one on other machines.
    for (const bool use_gpu : {true, false}) {
        ic::SetGpuEnabled(use_gpu);

        ic::CnnClassifier model(params);
        model.Build(3);
        REQUIRE(model.MutableHidden().outputs == 5);
        REQUIRE(model.MutableDense().inputs == 5);

        ic::CnnClassifier::Gradients gradients;
        model.LossAndGradient(matrix, rows, gradients);

        CheckGradients(model.MutableHidden().weights, gradients.hidden.weights, model, matrix,
                       rows, 11);
        CheckGradients(model.MutableHidden().bias, gradients.hidden.bias, model, matrix, rows, 1);
        CheckGradients(model.MutableDense().weights, gradients.dense.weights, model, matrix,
                       rows, 2);
        CheckGradients(model.MutableSecond().weights, gradients.second.weights, model, matrix,
                       rows, 7);
        CheckGradients(model.MutableFirst().weights, gradients.first.weights, model, matrix,
                       rows, 3);
    }
    ic::SetGpuEnabled(true);
}

TEST_CASE("CNN with a hidden layer survives saving and loading") {
    const ic::FeatureMatrix matrix = MakeImageProblem(12, 8, 1, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnParams params = SmallParams(8, 1);
    params.hidden = 6;
    params.momentum = 0.9f;
    ic::CnnClassifier original(params);
    original.Fit(matrix, rows, 2, ic::TrainingContext{});

    std::stringstream buffer;
    original.Serialise(buffer);
    ic::CnnClassifier restored;
    REQUIRE(restored.Deserialise(buffer));
    CHECK(restored.Params().hidden == 6);

    for (std::size_t row : rows) {
        const ic::Prediction a = original.Predict(matrix.Row(row), matrix.columns);
        const ic::Prediction b = restored.Predict(matrix.Row(row), matrix.columns);
        CHECK(a.label == b.label);
        for (std::size_t k = 0; k < a.scores.size(); ++k) {
            CHECK(a.scores[k] == Catch::Approx(b.scores[k]));
        }
    }
}

TEST_CASE("CNN works on colour input") {
    const ic::FeatureMatrix matrix = MakeImageProblem(4, 8, 3, 2);
    const std::vector<std::size_t> rows = AllRows(matrix);

    ic::CnnClassifier model(SmallParams(8, 3));
    model.Build(2);

    ic::CnnClassifier::Gradients gradients;
    model.LossAndGradient(matrix, rows, gradients);

    CheckGradients(model.MutableSecond().weights, gradients.second.weights, model, matrix, rows,
                   11);
}

TEST_CASE("CNN training drives the loss down") {
    const ic::FeatureMatrix matrix = MakeImageProblem(24, 8, 1, 2);

    ic::CnnParams params = SmallParams(8, 1);
    params.epochs = 25;
    params.learning_rate = 0.05f;

    ic::CnnClassifier model(params);
    model.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float>& history = model.LossHistory();
    REQUIRE(history.size() == 25);
    CHECK(history.back() < history.front());
}

TEST_CASE("CNN learns a spatial pattern that ignores pixel order") {
    // Class 0 has a bright left half, class 1 a bright right half. A model that could
    // not see the grid would have to rely on totals, which are equal here.
    const int size = 8;
    ic::FeatureMatrix matrix;
    matrix.columns = static_cast<std::size_t>(size) * size;
    matrix.rows = 16;
    matrix.data.assign(matrix.rows * matrix.columns, 0.0f);
    matrix.labels.resize(matrix.rows);

    std::mt19937 rng(9);
    std::uniform_real_distribution<float> noise(0.0f, 0.2f);

    for (std::size_t i = 0; i < matrix.rows; ++i) {
        const bool left = i % 2 == 0;
        matrix.labels[i] = left ? 0 : 1;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const bool bright = left ? x < size / 2 : x >= size / 2;
                matrix.data[i * matrix.columns + static_cast<std::size_t>(y) * size + x] =
                    (bright ? 0.9f : 0.1f) + noise(rng);
            }
        }
    }

    ic::CnnParams params = SmallParams(size, 1);
    params.epochs = 60;
    params.learning_rate = 0.05f;
    params.l2 = 0.0f;

    ic::CnnClassifier model(params);
    model.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    std::size_t correct = 0;
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        if (model.Predict(matrix.Row(row), matrix.columns).label == matrix.labels[row]) {
            ++correct;
        }
    }
    CHECK(correct >= matrix.rows - 1);
}

TEST_CASE("Interleaved pixels are rearranged into channel planes") {
    // Two pixels of RGB: R0 G0 B0 R1 G1 B1 becomes R0 R1 G0 G1 B0 B1.
    const std::vector<float> interleaved = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<float> planar(interleaved.size(), 0.0f);
    ic::InterleavedToPlanar(interleaved.data(), 3, 2, planar.data());
    CHECK(planar == std::vector<float>{1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12});
}

TEST_CASE("CNN reads each colour channel from its own plane") {
    // The network is wired by hand to look at the red channel only: a 1x1 first filter
    // with weight one on red and zero on green and blue, then straight through to a
    // score for class 1. A green image must leave it cold. Reading the interleaved row
    // as if it were planes put green values into the "red plane", which this catches.
    ic::CnnParams params = SmallParams(4, 3);
    params.filters_first = 1;
    params.filters_second = 1;
    params.kernel = 1;
    for (const bool use_gpu : {true, false}) {
        ic::SetGpuEnabled(use_gpu);

        ic::CnnClassifier model(params);
        model.Build(2);
        model.MutableFirst().weights = {1.0f, 0.0f, 0.0f};
        model.MutableFirst().bias = {0.0f};
        model.MutableSecond().weights = {1.0f};
        model.MutableSecond().bias = {0.0f};
        model.MutableDense().weights = {0.0f, 5.0f};
        model.MutableDense().bias = {0.0f, 0.0f};

        const auto image = [](int lit_channel) {
            std::vector<float> row(4 * 4 * 3, 0.0f);
            for (std::size_t p = 0; p < 16; ++p) {
                row[p * 3 + static_cast<std::size_t>(lit_channel)] = 1.0f;
            }
            return row;
        };

        const std::vector<float> green = image(1);
        const std::vector<float> red = image(0);
        const ic::Prediction on_green = model.Predict(green.data(), green.size());
        const ic::Prediction on_red = model.Predict(red.data(), red.size());

        CHECK(on_green.scores[1] == Catch::Approx(0.5f));
        CHECK(on_red.scores[1] > 0.99f);

        ic::FeatureMatrix batch;
        batch.columns = green.size();
        batch.rows = 2;
        batch.data = green;
        batch.data.insert(batch.data.end(), red.begin(), red.end());
        batch.labels = {0, 1};
        const std::vector<ic::Prediction> batched =
            model.PredictBatch(batch, {0, 1}, 1, ic::TrainingContext{});
        CHECK(batched[0].scores[1] == Catch::Approx(0.5f));
        CHECK(batched[1].scores[1] > 0.99f);
    }
    ic::SetGpuEnabled(true);
}

TEST_CASE("CNN rejects an input whose length does not match its configured shape") {
    ic::CnnClassifier model(SmallParams(8, 1));
    model.Build(2);

    const std::vector<float> wrong(10, 0.5f);
    const ic::Prediction prediction = model.Predict(wrong.data(), wrong.size());

    CHECK(prediction.scores.size() == 2);
    CHECK(prediction.scores[0] == 0.0f);
}
