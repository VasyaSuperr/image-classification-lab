#include "ic/svm.h"
#include "ic/tree.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <numeric>
#include <random>
#include <vector>

namespace {

std::vector<std::size_t> AllRows(const ic::FeatureMatrix& matrix) {
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

// Class 0 sits at low values of feature 0, class 1 at high values. Feature 1 is pure
// noise, so a correct tree must split on feature 0.
ic::FeatureMatrix MakeAxisAlignedProblem(std::size_t per_class) {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = per_class * 2;

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> noise(0.0f, 1.0f);

    for (std::size_t i = 0; i < per_class; ++i) {
        matrix.data.push_back(noise(rng) * 0.4f);
        matrix.data.push_back(noise(rng));
        matrix.labels.push_back(0);
    }
    for (std::size_t i = 0; i < per_class; ++i) {
        matrix.data.push_back(0.6f + noise(rng) * 0.4f);
        matrix.data.push_back(noise(rng));
        matrix.labels.push_back(1);
    }
    return matrix;
}

ic::FeatureMatrix MakeLinearlySeparable(std::size_t per_class) {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = per_class * 3;

    std::mt19937 rng(9);
    std::normal_distribution<float> jitter(0.0f, 0.25f);
    const float centres[3][2] = {{-3.0f, 0.0f}, {3.0f, 0.0f}, {0.0f, 4.0f}};

    for (int label = 0; label < 3; ++label) {
        for (std::size_t i = 0; i < per_class; ++i) {
            matrix.data.push_back(centres[label][0] + jitter(rng));
            matrix.data.push_back(centres[label][1] + jitter(rng));
            matrix.labels.push_back(label);
        }
    }
    return matrix;
}

float Accuracy(const ic::Classifier& model, const ic::FeatureMatrix& matrix) {
    std::size_t correct = 0;
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        if (model.Predict(matrix.Row(row), matrix.columns).label == matrix.labels[row]) {
            ++correct;
        }
    }
    return static_cast<float>(correct) / static_cast<float>(matrix.rows);
}

}  // namespace

TEST_CASE("Decision tree learns an axis-aligned boundary") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(40);

    ic::DecisionTreeClassifier tree;
    tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    CHECK(Accuracy(tree, matrix) > 0.95f);
}

TEST_CASE("Decision tree splits on the informative feature first") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(40);

    ic::DecisionTreeClassifier tree;
    tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    REQUIRE_FALSE(tree.Nodes().empty());
    CHECK(tree.Nodes().front().feature == 0);
}

TEST_CASE("Tree depth is limited by the depth parameter") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(60);

    ic::TreeParams params;
    params.max_depth = 2;

    ic::DecisionTreeClassifier tree(params);
    tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    CHECK(tree.Depth() <= 3);
}

TEST_CASE("A pure dataset produces a single leaf") {
    ic::FeatureMatrix matrix;
    matrix.columns = 2;
    matrix.rows = 4;
    matrix.data = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    matrix.labels = {1, 1, 1, 1};

    ic::DecisionTreeClassifier tree;
    tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    REQUIRE(tree.Nodes().size() == 1);
    CHECK(tree.Nodes().front().feature == -1);
}

TEST_CASE("Entropy and Gini both separate a clean problem") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(40);

    ic::TreeParams gini;
    gini.criterion = ic::SplitCriterion::kGini;
    ic::TreeParams entropy;
    entropy.criterion = ic::SplitCriterion::kEntropy;

    ic::DecisionTreeClassifier gini_tree(gini);
    ic::DecisionTreeClassifier entropy_tree(entropy);
    gini_tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});
    entropy_tree.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    CHECK(Accuracy(gini_tree, matrix) > 0.95f);
    CHECK(Accuracy(entropy_tree, matrix) > 0.95f);
}

TEST_CASE("Random forest grows the requested number of trees and classifies") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(40);

    ic::ForestParams params;
    params.tree_count = 12;

    ic::RandomForestClassifier forest(params);
    forest.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    CHECK(forest.TreeCount() == 12);
    CHECK(Accuracy(forest, matrix) > 0.9f);
}

TEST_CASE("Forest votes are averaged into a probability-like distribution") {
    const ic::FeatureMatrix matrix = MakeAxisAlignedProblem(30);

    ic::RandomForestClassifier forest;
    forest.Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    const ic::Prediction prediction = forest.Predict(matrix.Row(0), matrix.columns);
    const float total = prediction.scores[0] + prediction.scores[1];

    CHECK(total == Catch::Approx(1.0f).margin(0.01f));
}

TEST_CASE("Linear SVM separates three well-spaced classes") {
    const ic::FeatureMatrix matrix = MakeLinearlySeparable(25);

    ic::SvmParams params;
    params.epochs = 120;
    params.learning_rate = 0.05f;

    ic::SvmClassifier svm(params);
    svm.Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    CHECK(Accuracy(svm, matrix) > 0.9f);
}

TEST_CASE("SVM hinge loss falls during training") {
    const ic::FeatureMatrix matrix = MakeLinearlySeparable(25);

    ic::SvmParams params;
    params.epochs = 60;

    ic::SvmClassifier svm(params);
    svm.Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    const std::vector<float>& history = svm.LossHistory();
    REQUIRE(history.size() == 60);
    CHECK(history.back() < history.front());
}

TEST_CASE("SVM reports one epoch update per epoch") {
    const ic::FeatureMatrix matrix = MakeLinearlySeparable(10);

    ic::SvmParams params;
    params.epochs = 7;

    int updates = 0;
    ic::TrainingContext context;
    context.on_epoch = [&updates](const ic::EpochUpdate&) { ++updates; };

    ic::SvmClassifier svm(params);
    svm.Fit(matrix, AllRows(matrix), 3, context);

    CHECK(updates == 7);
}
