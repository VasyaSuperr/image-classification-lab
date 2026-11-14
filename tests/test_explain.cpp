#include "ic/cnn.h"
#include "ic/experiment.h"
#include "ic/mlp.h"
#include "ic/softmax.h"
#include "ic/explain.h"
#include "ic/visualise.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>

namespace {

ic::Image Grey(int size, std::uint8_t value) {
    ic::Image image;
    image.width = size;
    image.height = size;
    image.channels = 1;
    image.pixels.assign(static_cast<std::size_t>(size) * size, value);
    return image;
}

// Dark on the left half, bright on the right: one vertical edge down the middle.
ic::Image VerticalEdge(int size) {
    ic::Image image = Grey(size, 20);
    for (int y = 0; y < size; ++y) {
        for (int x = size / 2; x < size; ++x) {
            image.pixels[static_cast<std::size_t>(y) * size + x] = 220;
        }
    }
    return image;
}

// Two classes of 8x8 grey images told apart by which half is bright, with noise.
ic::Dataset MakeHalves(std::size_t per_class) {
    ic::Dataset dataset;
    dataset.class_names = {"left", "right"};
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> noise(0, 60);
    for (std::size_t i = 0; i < per_class * 2; ++i) {
        ic::Sample sample;
        sample.label = static_cast<int>(i % 2);
        sample.image = Grey(8, 0);
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const bool bright = sample.label == 0 ? x < 4 : x >= 4;
                sample.image.pixels[static_cast<std::size_t>(y) * 8 + x] =
                    static_cast<std::uint8_t>((bright ? 170 : 40) + noise(rng));
            }
        }
        dataset.samples.push_back(std::move(sample));
    }
    return dataset;
}

}  // namespace

TEST_CASE("Every extractor is recognised by its representation") {
    ic::PreprocessSpec spec;
    spec.size = 16;
    spec.grayscale = true;
    for (ic::FeatureKind kind : ic::kAllFeatureKinds) {
        const auto extractor = ic::MakeExtractor(kind, spec);
        REQUIRE(ic::KindOfExtractor(*extractor).has_value());
        CHECK(*ic::KindOfExtractor(*extractor) == kind);
    }
}

TEST_CASE("Edge strength is zero on a flat image and strongest at the edge") {
    const ic::Image flat = ic::GradientMagnitude(Grey(16, 90));
    CHECK(std::all_of(flat.pixels.begin(), flat.pixels.end(), [](auto v) { return v == 0; }));

    const ic::Image edge = ic::GradientMagnitude(VerticalEdge(16));
    REQUIRE(edge.width == 16);
    CHECK(edge.pixels[5 * 16 + 8] == 255);  // either side of the step
    CHECK(edge.pixels[5 * 16 + 7] == 255);
    CHECK(edge.pixels[5 * 16 + 2] == 0);
}

TEST_CASE("HOG cells put a vertical edge in the horizontal-gradient bin") {
    const ic::HogCells cells = ic::ComputeHogCells(VerticalEdge(16), 16);
    REQUIRE(cells.cells_x == 2);
    REQUIRE(cells.cells_y == 2);
    // The brightness changes from left to right, a gradient at 0 degrees: bin 0.
    for (int y = 0; y < 2; ++y) {
        float total = 0.0f;
        for (int bin = 0; bin < ic::kHogBins; ++bin) {
            total += cells.At(0, y, bin) + cells.At(1, y, bin);
        }
        CHECK(total > 0.0f);
        CHECK(cells.At(0, y, 0) + cells.At(1, y, 0) == Catch::Approx(total));
    }
}

TEST_CASE("The cells drawn are the ones the HOG features are made of") {
    ic::PreprocessSpec spec;
    spec.size = 16;
    spec.grayscale = true;
    const ic::Image image = VerticalEdge(16);
    const std::vector<float> features = ic::MakeExtractor(ic::FeatureKind::kHog, spec)->Transform(image);
    const ic::HogCells cells = ic::ComputeHogCells(image, 16);

    // One block of 2x2 cells at 16 pixels: the four histograms, L2-normalised.
    REQUIRE(features.size() == cells.histograms.size());
    const float norm = std::sqrt(std::inner_product(cells.histograms.begin(),
                                                    cells.histograms.end(),
                                                    cells.histograms.begin(), 0.0f)) +
                       1e-6f;
    for (std::size_t i = 0; i < features.size(); ++i) {
        CHECK(features[i] == Catch::Approx(cells.histograms[i] / norm).margin(1e-5));
    }
}

TEST_CASE("PCA rebuilds the mean from nothing and the image from its features") {
    const ic::Dataset dataset = MakeHalves(40);
    ic::PreprocessSpec spec;
    spec.size = 8;
    spec.grayscale = true;
    ic::PcaParams params;
    params.components = 16;
    ic::PcaExtractor pca(spec, params);
    std::vector<std::size_t> rows(dataset.samples.size());
    std::iota(rows.begin(), rows.end(), 0);
    pca.Fit(dataset, rows);

    const ic::Image mean = ic::PcaReconstruct(pca, {}, 8, 1);
    REQUIRE(mean.pixels.size() == 64);
    for (std::size_t i = 0; i < 64; ++i) {
        CHECK(mean.pixels[i] == static_cast<std::uint8_t>(std::lround(pca.Mean()[i] * 255.0f)));
    }

    const ic::Image& original = dataset.samples[3].image;
    const ic::Image rebuilt = ic::PcaReconstruct(pca, pca.Transform(original), 8, 1);
    double error = 0.0;
    double from_mean = 0.0;
    for (std::size_t i = 0; i < 64; ++i) {
        error += std::abs(static_cast<int>(rebuilt.pixels[i]) - original.pixels[i]);
        from_mean += std::abs(static_cast<int>(mean.pixels[i]) - original.pixels[i]);
    }
    // The features carry the image: rebuilt from them it is far closer than the mean.
    CHECK(error < from_mean * 0.6);

    const ic::Image component = ic::PcaComponentImage(pca, 0, 8, 1);
    CHECK(component.width == 8);
    CHECK(ic::PcaComponentImage(pca, 99, 8, 1).Empty());
}

TEST_CASE("A run says which rows its kept model trained on and which it never saw") {
    const ic::Dataset dataset = MakeHalves(20);
    ic::PreprocessSpec preprocess;
    preprocess.size = 8;
    preprocess.grayscale = true;

    for (int folds : {0, 4}) {
        ic::ExperimentSpec spec;
        spec.classifier_kind = ic::ClassifierKind::kNearestCentroid;
        spec.fold_count = folds;
        spec.augment.enabled = true;  // augmented rows must not leak into either list
        const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);
        REQUIRE(result.Ok());

        const std::set<std::size_t> train(result.model_train_rows.begin(),
                                          result.model_train_rows.end());
        CHECK(!result.model_test_rows.empty());
        for (std::size_t row : result.model_test_rows) {
            CHECK(row < dataset.samples.size());
            CHECK(train.count(row) == 0);
        }
        CHECK(train.size() + result.model_test_rows.size() == dataset.samples.size());
    }
}

namespace {

// The halves dataset as raw pixel features, every row a training row.
ic::FeatureMatrix HalvesMatrix(const ic::Dataset& dataset, std::vector<std::size_t>& rows) {
    ic::PreprocessSpec spec;
    spec.size = 8;
    spec.grayscale = true;
    const ic::FeatureMatrix matrix =
        ic::ExtractAll(dataset, *ic::MakeExtractor(ic::FeatureKind::kRawPixels, spec));
    rows.resize(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return matrix;
}

std::vector<float> RowOf(const ic::FeatureMatrix& matrix, std::size_t row) {
    return std::vector<float>(matrix.Row(row), matrix.Row(row) + matrix.columns);
}

}  // namespace

TEST_CASE("Features are named and located on the image they came from") {
    ic::PreprocessSpec spec;
    spec.size = 16;
    spec.grayscale = true;
    CHECK(ic::DescribeFeature(ic::FeatureKind::kRawPixels, 16 * 3 + 5, spec) == "pixel 5, 3");
    const auto pixel = ic::FeatureLocation(ic::FeatureKind::kRawPixels, 16 * 3 + 5, spec);
    REQUIRE(pixel.has_value());
    CHECK(pixel->x == 5);
    CHECK(pixel->y == 3);

    // One block of 2x2 cells at 16 pixels: left-top, right-top, left-bottom, right-bottom.
    const auto first = ic::FeatureLocation(ic::FeatureKind::kHog, 0, spec);
    const auto second = ic::FeatureLocation(ic::FeatureKind::kHog, ic::kHogBins, spec);
    const auto third = ic::FeatureLocation(ic::FeatureKind::kHog, 2 * ic::kHogBins + 4, spec);
    REQUIRE((first && second && third));
    CHECK((first->x == 0 && first->y == 0));
    CHECK((second->x == 8 && second->y == 0));
    CHECK((third->x == 0 && third->y == 8 && third->width == 8));
    CHECK(ic::DescribeFeature(ic::FeatureKind::kHog, 2 * ic::kHogBins + 4, spec) ==
          "square 0, 1: direction 5 (80-100 deg)");
    CHECK(!ic::FeatureLocation(ic::FeatureKind::kHog, 4 * ic::kHogBins, spec).has_value());
    CHECK(!ic::FeatureLocation(ic::FeatureKind::kPca, 0, spec).has_value());
}

TEST_CASE("The neighbours shown are the ones k-NN voted with") {
    const ic::Dataset dataset = MakeHalves(15);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    ic::KnnParams params;
    params.k = 5;
    ic::KnnClassifier knn(params);
    knn.Fit(matrix, rows, 2, {});

    const std::vector<float> query = RowOf(matrix, 7);
    const std::vector<ic::Neighbour> neighbours = ic::KnnNeighbours(knn, query);
    REQUIRE(neighbours.size() == 5);
    CHECK(neighbours[0].stored == 7);  // a stored image is its own nearest neighbour
    CHECK(neighbours[0].distance == 0.0f);
    for (std::size_t i = 1; i < neighbours.size(); ++i) {
        CHECK(neighbours[i - 1].distance <= neighbours[i].distance);
    }

    std::vector<float> votes(2, 0.0f);
    for (const ic::Neighbour& neighbour : neighbours) {
        votes[static_cast<std::size_t>(neighbour.label)] += 1.0f;
    }
    const ic::Prediction prediction = knn.Predict(query.data(), query.size());
    CHECK(votes[static_cast<std::size_t>(prediction.label)] >= 3.0f);
}

TEST_CASE("Naive Bayes evidence adds up to the gap between the two scores") {
    const ic::Dataset dataset = MakeHalves(15);  // equal classes, so equal priors
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    ic::NaiveBayesClassifier bayes;
    bayes.Fit(matrix, rows, 2, {});

    const std::vector<float> query = RowOf(matrix, 4);
    const ic::Prediction prediction = bayes.Predict(query.data(), query.size());
    const std::vector<float> evidence = ic::NaiveBayesEvidence(bayes, query, 0, 1);
    REQUIRE(evidence.size() == query.size());
    const double total = std::accumulate(evidence.begin(), evidence.end(), 0.0);
    CHECK(total == Catch::Approx(prediction.scores[0] - prediction.scores[1]).epsilon(1e-3));
}

TEST_CASE("HOG features fold back onto their cells") {
    // 32 pixels: 4 x 4 cells, 3 x 3 blocks of 2 x 2 cells, 9 bins each.
    std::vector<float> features(3 * 3 * 4 * ic::kHogBins, 0.0f);
    // Block 0 is cells (0,0) (1,0) (0,1) (1,1); its second cell is (1, 0). Bin 2 there.
    features[1 * ic::kHogBins + 2] = 0.6f;
    // Block 1 is cells (1,0) (2,0) ...; its first cell is (1, 0) again.
    features[4 * ic::kHogBins + 0 * ic::kHogBins + 2] = 0.2f;
    const std::vector<float> cells = ic::HogFeaturesPerCell(features, 32);
    REQUIRE(cells.size() == static_cast<std::size_t>(4 * 4 * ic::kHogBins));
    // Cell (1, 0) sits in two blocks, so its value is the mean of the two.
    CHECK(cells[(0 * 4 + 1) * ic::kHogBins + 2] == Catch::Approx(0.4f));
    CHECK(cells[(0 * 4 + 0) * ic::kHogBins + 2] == Catch::Approx(0.0f));
    CHECK(ic::HogFeaturesPerCell(std::vector<float>(10000, 0.0f), 32).empty());
}

TEST_CASE("Naive Bayes scores are the log prior plus every term") {
    const ic::Dataset dataset = MakeHalves(15);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    // Unequal classes, so the priors differ and must be counted.
    rows.erase(rows.begin(), rows.begin() + 3);  // labels alternate, so 0 loses one more
    ic::NaiveBayesClassifier bayes;
    bayes.Fit(matrix, rows, 2, {});

    const std::vector<float> query = RowOf(matrix, 7);
    const ic::Prediction prediction = bayes.Predict(query.data(), query.size());
    REQUIRE(bayes.LogPriors().size() == 2);
    CHECK(bayes.LogPriors()[0] != Catch::Approx(bayes.LogPriors()[1]));
    for (std::size_t label = 0; label < 2; ++label) {
        double score = bayes.LogPriors()[label];
        for (std::size_t f = 0; f < query.size(); ++f) {
            score += ic::NaiveBayesTerm(bayes, label, f, query[f]);
        }
        CHECK(score == Catch::Approx(prediction.scores[label]).epsilon(1e-4));
    }
    CHECK(ic::NaiveBayesTerm(bayes, 5, 0, 0.0f) == 0.0f);
}

TEST_CASE("Linear contributions are each weight times its value") {
    const ic::Dataset dataset = MakeHalves(15);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    ic::SvmParams params;
    params.epochs = 20;
    ic::SvmClassifier svm(params);
    svm.Fit(matrix, rows, 2, {});

    const std::vector<float> query = RowOf(matrix, 3);
    const std::vector<float> contributions = ic::LinearContributions(svm, query, 1);
    const std::vector<float> weights = ic::ClassWeights(svm, 1);
    REQUIRE(contributions.size() == query.size());
    for (std::size_t c = 0; c < query.size(); ++c) {
        CHECK(contributions[c] == Catch::Approx(weights[c] * query[c]));
    }

    ic::KnnClassifier knn;
    knn.Fit(matrix, rows, 2, {});
    CHECK(ic::LinearContributions(knn, query, 0).empty());

    // The MLP has class weights for its heat maps but is not a linear model.
    ic::MlpParams mlp_params;
    mlp_params.epochs = 2;
    ic::MlpClassifier mlp(mlp_params);
    mlp.Fit(matrix, rows, 2, {});
    CHECK(ic::LinearContributions(mlp, query, 0).empty());
}

TEST_CASE("The tree path ends in the leaf Predict answers from") {
    const ic::Dataset dataset = MakeHalves(20);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    ic::DecisionTreeClassifier tree;
    tree.Fit(matrix, rows, 2, {});

    for (std::size_t row : {0u, 5u, 11u}) {
        const std::vector<float> query = RowOf(matrix, row);
        const std::vector<ic::TreeStep> path = ic::TreePath(tree, query);
        REQUIRE(!path.empty());
        CHECK(path.back().feature == -1);
        for (std::size_t i = 0; i + 1 < path.size(); ++i) {
            CHECK(path[i].value == query[static_cast<std::size_t>(path[i].feature)]);
            CHECK(path[i].went_left == (path[i].value <= path[i].threshold));
        }
        const auto& leaf = tree.Nodes()[static_cast<std::size_t>(path.back().node)];
        CHECK(leaf.distribution == tree.Predict(query.data(), query.size()).scores);
    }
}

TEST_CASE("Every tree of the forest is asked for its vote") {
    const ic::Dataset dataset = MakeHalves(20);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    ic::ForestParams params;
    params.tree_count = 7;
    ic::RandomForestClassifier forest(params);
    forest.Fit(matrix, rows, 2, {});

    const std::vector<float> query = RowOf(matrix, 2);
    const std::vector<int> votes = ic::ForestVotes(forest, query);
    REQUIRE(votes.size() == 7);
    for (std::size_t t = 0; t < votes.size(); ++t) {
        CHECK(votes[t] == forest.Trees()[t].Predict(query.data(), query.size()).label);
    }
}

TEST_CASE("Raw pixel features turn back into the image") {
    const ic::Dataset dataset = MakeHalves(2);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    const ic::Image image = ic::RawFeaturesToImage(matrix.Row(1), 8, 1);
    CHECK(image.pixels == dataset.samples[1].image.pixels);
}

namespace {

// The image is classified, then a step is taken towards the class the model liked
// least, so the loss there is large and a correct step has to lower it visibly.
void ChecksOneStep(const ic::Classifier& model, const std::vector<float>& query) {
    const ic::Prediction before = model.Predict(query.data(), query.size());
    const int target = before.label == 0 ? 1 : 0;

    std::unique_ptr<ic::SingleImageTrainer> trainer = ic::SingleImageTrainer::Create(model);
    REQUIRE(trainer != nullptr);
    const ic::BackpropStep step = trainer->Step(query, target);

    CHECK(trainer->Steps() == 1);
    CHECK(step.target == target);
    CHECK(step.learning_rate > 0.0f);
    REQUIRE(step.before.size() == 2);
    CHECK(step.before == before.scores);
    CHECK(step.output_error[static_cast<std::size_t>(target)] ==
          Catch::Approx(before.scores[static_cast<std::size_t>(target)] - 1.0f));
    CHECK(step.loss_after < step.loss_before);
    CHECK(step.after[static_cast<std::size_t>(target)] > step.before[static_cast<std::size_t>(target)]);
    REQUIRE(!step.layers.empty());
    for (const ic::LayerStep& layer : step.layers) {
        CHECK(layer.parameters > 0);
        CHECK(layer.gradient_size > 0.0f);
    }

    // The copy learned; the model it was copied from did not.
    CHECK(model.Predict(query.data(), query.size()).scores == before.scores);
    CHECK(trainer->Model().Predict(query.data(), query.size()).scores == step.after);
}

}  // namespace

TEST_CASE("A training step on one image lowers its loss and leaves the model alone") {
    const ic::Dataset dataset = MakeHalves(15);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    const std::vector<float> query = RowOf(matrix, 6);

    SECTION("softmax regression") {
        ic::SoftmaxParams params;
        params.epochs = 5;
        ic::SoftmaxClassifier model(params);
        model.Fit(matrix, rows, 2, {});
        ChecksOneStep(model, query);
        CHECK(ic::SingleImageTrainer::Create(model)->Step(query, 0).layers.size() == 1);
    }
    SECTION("MLP") {
        ic::MlpParams params;
        params.hidden_layers = {12, 6};
        params.epochs = 5;
        ic::MlpClassifier model(params);
        model.Fit(matrix, rows, 2, {});
        ChecksOneStep(model, query);
        CHECK(ic::SingleImageTrainer::Create(model)->Step(query, 0).layers.size() == 3);
    }
    SECTION("CNN") {
        ic::CnnParams params;
        params.input_size = 8;
        params.input_channels = 1;
        params.filters_first = 4;
        params.filters_second = 6;
        params.hidden = 8;
        params.epochs = 2;
        params.learning_rate = 0.01f;
        ic::CnnClassifier model(params);
        model.Fit(matrix, rows, 2, {});
        ChecksOneStep(model, query);
        const ic::BackpropStep step = ic::SingleImageTrainer::Create(model)->Step(query, 0);
        CHECK(step.layers.size() == 4);
        CHECK(step.first_filter_gradient.size() == model.First().weights.size());
    }

    ic::KnnClassifier knn;
    knn.Fit(matrix, rows, 2, {});
    CHECK(ic::SingleImageTrainer::Create(knn) == nullptr);
}

TEST_CASE("The traced forward pass is the one Predict runs") {
    const ic::Dataset dataset = MakeHalves(15);
    std::vector<std::size_t> rows;
    const ic::FeatureMatrix matrix = HalvesMatrix(dataset, rows);
    const std::vector<float> query = RowOf(matrix, 9);

    ic::MlpParams mlp_params;
    mlp_params.hidden_layers = {10};
    mlp_params.epochs = 3;
    ic::MlpClassifier mlp(mlp_params);
    mlp.Fit(matrix, rows, 2, {});
    const std::vector<std::vector<float>> layers = mlp.Trace(query.data());
    REQUIRE(layers.size() == 3);
    CHECK(layers[0] == query);
    CHECK(layers[1].size() == 10);
    CHECK(layers[2] == mlp.Predict(query.data(), query.size()).scores);

    ic::CnnParams params;
    params.input_size = 8;
    params.input_channels = 1;
    params.filters_first = 3;
    params.filters_second = 5;
    params.hidden = 0;
    params.epochs = 1;
    ic::CnnClassifier cnn(params);
    cnn.Fit(matrix, rows, 2, {});
    const ic::CnnClassifier::Trace trace = cnn.TraceForward(query.data());
    CHECK(trace.size == 8);
    CHECK(trace.half == 4);
    CHECK(trace.quarter == 2);
    CHECK(trace.conv_first.size() == 3u * 8 * 8);
    CHECK(trace.conv_second.size() == 5u * 4 * 4);
    CHECK(trace.pool_second.size() == 5u * 2 * 2);
    CHECK(trace.hidden.empty());
    CHECK(trace.output == cnn.Predict(query.data(), query.size()).scores);
    // After a ReLU nothing is negative.
    CHECK(*std::min_element(trace.conv_first.begin(), trace.conv_first.end()) >= 0.0f);
}

TEST_CASE("Feature maps and filters become pictures") {
    const std::vector<float> plane = {0.0f, 0.5f, 1.0f, 2.0f};
    const ic::Image map = ic::PlaneToImage(plane.data(), 2);
    CHECK(map.pixels == std::vector<std::uint8_t>{0, 64, 128, 255});
    const std::vector<float> dark(4, 0.0f);
    CHECK(ic::PlaneToImage(dark.data(), 2).pixels == std::vector<std::uint8_t>(4, 0));

    // Two input channels are summed into one picture of the kernel's size.
    const std::vector<float> filter = {1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f};
    const ic::Image picture = ic::FilterToImage(filter.data(), 2, 2);
    CHECK(picture.width == 2);
    CHECK(picture.height == 2);
}
