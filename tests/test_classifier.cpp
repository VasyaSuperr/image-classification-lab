#include "ic/classifier.h"
#include "ic/metrics.h"
#include "ic/softmax.h"
#include "ic/split.h"
#include "ic/svm.h"

#include <catch2/catch_test_macros.hpp>

#include <catch2/catch_approx.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {

// Two well-separated clusters in two dimensions: class 0 near the origin,
// class 1 near (10, 10).
ic::FeatureMatrix MakeTwoClusters() {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    const std::vector<std::pair<float, float>> points = {
        {0.0f, 0.0f}, {0.5f, 0.2f}, {0.2f, 0.4f}, {0.1f, 0.1f},
        {10.0f, 10.0f}, {10.5f, 9.8f}, {9.7f, 10.3f}, {10.2f, 10.1f},
    };
    for (std::size_t i = 0; i < points.size(); ++i) {
        matrix.data.push_back(points[i].first);
        matrix.data.push_back(points[i].second);
        matrix.labels.push_back(i < 4 ? 0 : 1);
    }
    matrix.rows = points.size();
    return matrix;
}

std::vector<std::size_t> AllRows(const ic::FeatureMatrix& matrix) {
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

}  // namespace

TEST_CASE("k-NN separates two clusters") {
    const ic::FeatureMatrix matrix = MakeTwoClusters();
    ic::KnnClassifier knn(ic::KnnParams{3, ic::DistanceMetric::kEuclidean, false});
    knn.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> near_origin = {0.3f, 0.3f};
    const std::vector<float> far_away = {9.9f, 10.0f};

    CHECK(knn.Predict(near_origin.data(), 2).label == 0);
    CHECK(knn.Predict(far_away.data(), 2).label == 1);
}

TEST_CASE("k-NN with k of one returns the label of the closest point") {
    const ic::FeatureMatrix matrix = MakeTwoClusters();
    ic::KnnClassifier knn(ic::KnnParams{1, ic::DistanceMetric::kEuclidean, false});
    knn.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> query = {10.0f, 10.0f};
    CHECK(knn.Predict(query.data(), 2).label == 1);
}

TEST_CASE("k-NN k larger than the training set does not read past the end") {
    const ic::FeatureMatrix matrix = MakeTwoClusters();
    ic::KnnClassifier knn(ic::KnnParams{999, ic::DistanceMetric::kEuclidean, false});
    knn.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> query = {0.0f, 0.0f};
    const ic::Prediction prediction = knn.Predict(query.data(), 2);
    CHECK(prediction.scores.size() == 2);
}

TEST_CASE("Distance metrics agree on identical vectors") {
    const std::vector<float> a = {1.0f, 2.0f, 3.0f};

    CHECK(ic::Distance(a.data(), a.data(), 3, ic::DistanceMetric::kEuclidean) == 0.0f);
    CHECK(ic::Distance(a.data(), a.data(), 3, ic::DistanceMetric::kManhattan) == 0.0f);
    CHECK(ic::Distance(a.data(), a.data(), 3, ic::DistanceMetric::kCosine) < 1e-5f);
}

TEST_CASE("Cosine distance ignores magnitude") {
    const std::vector<float> a = {1.0f, 0.0f};
    const std::vector<float> b = {50.0f, 0.0f};

    CHECK(ic::Distance(a.data(), b.data(), 2, ic::DistanceMetric::kCosine) < 1e-5f);
    CHECK(ic::Distance(a.data(), b.data(), 2, ic::DistanceMetric::kEuclidean) > 40.0f);
}

TEST_CASE("Nearest centroid separates two clusters") {
    const ic::FeatureMatrix matrix = MakeTwoClusters();
    ic::NearestCentroidClassifier centroid;
    centroid.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float> near_origin = {1.0f, 1.0f};
    const std::vector<float> far_away = {8.0f, 9.0f};

    CHECK(centroid.Predict(near_origin.data(), 2).label == 0);
    CHECK(centroid.Predict(far_away.data(), 2).label == 1);
}

TEST_CASE("Centroid of a class is the mean of its rows") {
    const ic::FeatureMatrix matrix = MakeTwoClusters();
    ic::NearestCentroidClassifier centroid;
    centroid.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const std::vector<float>& centroids = centroid.Centroids();
    REQUIRE(centroids.size() == 4);
    CHECK(centroids[0] == Catch::Approx(0.2f).margin(0.01f));
    CHECK(centroids[1] == Catch::Approx(0.175f).margin(0.01f));
}

TEST_CASE("Perfect predictions give accuracy of one and no off-diagonal entries") {
    const std::vector<int> actual = {0, 1, 2, 1};

    const ic::EvaluationResult result = ic::Evaluate(actual, actual, 3);

    CHECK(result.accuracy == 1.0f);
    CHECK(result.MacroF1() == 1.0f);
    CHECK(result.At(0, 1) == 0);
    CHECK(result.At(1, 1) == 2);
}

TEST_CASE("Confusion matrix records true class by row and prediction by column") {
    const std::vector<int> actual = {0, 0, 1};
    const std::vector<int> predicted = {0, 1, 1};

    const ic::EvaluationResult result = ic::Evaluate(actual, predicted, 2);

    CHECK(result.At(0, 0) == 1);
    CHECK(result.At(0, 1) == 1);
    CHECK(result.At(1, 1) == 1);
    CHECK(result.accuracy == Catch::Approx(2.0f / 3.0f));
}

TEST_CASE("Precision and recall differ when a class is over-predicted") {
    const std::vector<int> actual = {0, 0, 1, 1};
    const std::vector<int> predicted = {1, 1, 1, 1};

    const ic::EvaluationResult result = ic::Evaluate(actual, predicted, 2);

    CHECK(result.per_class[1].recall == 1.0f);
    CHECK(result.per_class[1].precision == 0.5f);
    CHECK(result.per_class[0].recall == 0.0f);
}

TEST_CASE("Stratified split keeps every class in both parts") {
    const std::vector<int> labels = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2};

    const ic::Split split = ic::StratifiedSplit(labels, 0.25f, 42);

    REQUIRE_FALSE(split.train.empty());
    REQUIRE_FALSE(split.test.empty());

    std::vector<bool> in_train(3, false);
    std::vector<bool> in_test(3, false);
    for (std::size_t index : split.train) {
        in_train[static_cast<std::size_t>(labels[index])] = true;
    }
    for (std::size_t index : split.test) {
        in_test[static_cast<std::size_t>(labels[index])] = true;
    }

    CHECK(in_train[0]);
    CHECK(in_train[1]);
    CHECK(in_train[2]);
    CHECK(in_test[0]);
    CHECK(in_test[1]);
    CHECK(in_test[2]);
}

TEST_CASE("Split covers every sample exactly once") {
    const std::vector<int> labels = {0, 0, 1, 1, 2, 2, 2};

    const ic::Split split = ic::StratifiedSplit(labels, 0.3f, 7);

    CHECK(split.train.size() + split.test.size() == labels.size());
}

TEST_CASE("The same seed reproduces the same split") {
    const std::vector<int> labels = {0, 0, 0, 1, 1, 1, 2, 2, 2};

    CHECK(ic::StratifiedSplit(labels, 0.3f, 99).test ==
          ic::StratifiedSplit(labels, 0.3f, 99).test);
}

TEST_CASE("Folds partition the dataset without overlap") {
    const std::vector<int> labels = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};

    const auto folds = ic::StratifiedFolds(labels, 4, 3);

    REQUIRE(folds.size() == 4);

    std::vector<std::size_t> all;
    for (const auto& fold : folds) {
        all.insert(all.end(), fold.begin(), fold.end());
    }
    std::sort(all.begin(), all.end());

    CHECK(all.size() == labels.size());
    CHECK(std::adjacent_find(all.begin(), all.end()) == all.end());
}

TEST_CASE("Each fold becomes the test set exactly once") {
    const std::vector<int> labels = {0, 0, 0, 0, 1, 1, 1, 1};

    const auto folds = ic::StratifiedFolds(labels, 4, 11);
    const ic::Split split = ic::SplitForFold(folds, 2);

    CHECK(split.test == folds[2]);
    CHECK(split.train.size() == labels.size() - folds[2].size());
}

TEST_CASE("Folding a standardisation into linear weights gives the same scores") {
    ic::Standardisation standardisation;
    standardisation.mean = {0.5f, -2.0f, 10.0f};
    standardisation.scale = {4.0f, 0.25f, 1.0f};

    // Weights learned on standardised features, two classes of three columns.
    std::vector<float> weights = {0.3f, -1.2f, 0.7f, -0.4f, 0.9f, 0.05f};
    std::vector<float> bias = {0.1f, -0.2f};
    const std::vector<float> learned_weights = weights;
    const std::vector<float> learned_bias = bias;
    ic::FoldStandardisation(standardisation, weights, bias, 2, 3);

    const std::vector<float> raw = {1.5f, 3.0f, 7.0f};
    for (std::size_t k = 0; k < 2; ++k) {
        float on_standardised = learned_bias[k];
        float on_raw = bias[k];
        for (std::size_t c = 0; c < 3; ++c) {
            const float standardised =
                (raw[c] - standardisation.mean[c]) * standardisation.scale[c];
            on_standardised += learned_weights[k * 3 + c] * standardised;
            on_raw += weights[k * 3 + c] * raw[c];
        }
        CHECK(on_raw == Catch::Approx(on_standardised).margin(1e-4));
    }
}

TEST_CASE("Standardised rows have zero mean and unit variance") {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = 4;
    matrix.data = {1.0f, 5.0f, 3.0f, 5.0f, 5.0f, 5.0f, 7.0f, 5.0f};
    matrix.labels = {0, 1, 0, 1};

    ic::Standardisation standardisation;
    const ic::FeatureMatrix scaled = ic::StandardiseRows(matrix, {0, 1, 2, 3}, standardisation);
    CHECK(standardisation.mean[0] == Catch::Approx(4.0f));
    double mean = 0.0;
    double squares = 0.0;
    for (std::size_t r = 0; r < 4; ++r) {
        mean += scaled.Row(r)[0];
        squares += scaled.Row(r)[0] * scaled.Row(r)[0];
        // The constant column is centred and left unscaled rather than divided by zero.
        CHECK(scaled.Row(r)[1] == Catch::Approx(0.0f));
    }
    CHECK(mean == Catch::Approx(0.0).margin(1e-5));
    CHECK(squares / 4.0 == Catch::Approx(1.0));
    CHECK(scaled.labels == matrix.labels);
}

TEST_CASE("Linear models learn features with a large offset and scale") {
    // The two clusters again, shifted by 500 and stretched by 300: the shape of the
    // problem is unchanged, but unstandardised gradient steps at the default rates blow
    // up on inputs this size, which is what happened to raw pixels on CIFAR-10.
    ic::FeatureMatrix matrix = MakeTwoClusters();
    for (float& value : matrix.data) {
        value = value * 300.0f + 500.0f;
    }
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);

    ic::SoftmaxClassifier softmax;
    softmax.Fit(matrix, rows, 2, ic::TrainingContext{});
    ic::SvmClassifier svm;
    svm.Fit(matrix, rows, 2, ic::TrainingContext{});

    for (std::size_t row : rows) {
        CHECK(softmax.Predict(matrix.Row(row), matrix.columns).label == matrix.labels[row]);
        CHECK(svm.Predict(matrix.Row(row), matrix.columns).label == matrix.labels[row]);
    }
    CHECK(std::isfinite(softmax.LossHistory().back()));
}
