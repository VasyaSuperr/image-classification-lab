#include "ic/model_io.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace {

ic::FeatureMatrix MakeProblem(std::size_t rows, std::size_t columns, std::size_t classes) {
    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.data.resize(rows * columns);
    matrix.labels.resize(rows);

    std::mt19937 rng(77);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);

    for (std::size_t i = 0; i < rows; ++i) {
        const int label = static_cast<int>(i % classes);
        for (std::size_t c = 0; c < columns; ++c) {
            matrix.data[i * columns + c] = values(rng) + static_cast<float>(label) * 2.0f;
        }
        matrix.labels[i] = label;
    }
    return matrix;
}

std::vector<std::size_t> AllRows(const ic::FeatureMatrix& matrix) {
    std::vector<std::size_t> rows(matrix.rows);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

// Trains a classifier, serialises it, deserialises into a fresh one, and checks the
// two agree on every row. A truncated field shows up here and nowhere else.
void CheckRoundTrip(ic::ClassifierKind kind, const ic::ExperimentSpec& spec) {
    const ic::FeatureMatrix matrix = MakeProblem(30, 6, 3);

    ic::ExperimentSpec configured = spec;
    configured.classifier_kind = kind;

    std::unique_ptr<ic::Classifier> original = ic::MakeClassifier(configured);
    original->Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    original->Serialise(buffer);

    std::unique_ptr<ic::Classifier> restored = ic::MakeClassifier(configured);
    REQUIRE(restored->Deserialise(buffer));

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        const ic::Prediction before = original->Predict(matrix.Row(row), matrix.columns);
        const ic::Prediction after = restored->Predict(matrix.Row(row), matrix.columns);

        REQUIRE(before.label == after.label);
        REQUIRE(before.scores.size() == after.scores.size());
        for (std::size_t i = 0; i < before.scores.size(); ++i) {
            CHECK(before.scores[i] == Catch::Approx(after.scores[i]).margin(1e-5f));
        }
    }
}

class TempDir {
public:
    TempDir() {
        path_ = std::filesystem::temp_directory_path() /
                ("ic_models_" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path& Path() const { return path_; }

private:
    std::filesystem::path path_;
};

}  // namespace

TEST_CASE("k-NN survives a save and load round trip") {
    CheckRoundTrip(ic::ClassifierKind::kKnn, ic::ExperimentSpec{});
}

TEST_CASE("Nearest centroid survives a save and load round trip") {
    CheckRoundTrip(ic::ClassifierKind::kNearestCentroid, ic::ExperimentSpec{});
}

TEST_CASE("Naive Bayes survives a save and load round trip") {
    CheckRoundTrip(ic::ClassifierKind::kNaiveBayes, ic::ExperimentSpec{});
}

TEST_CASE("Softmax survives a save and load round trip") {
    ic::ExperimentSpec spec;
    spec.softmax.epochs = 10;
    CheckRoundTrip(ic::ClassifierKind::kSoftmax, spec);
}

TEST_CASE("Linear SVM survives a save and load round trip") {
    ic::ExperimentSpec spec;
    spec.svm.epochs = 10;
    CheckRoundTrip(ic::ClassifierKind::kSvm, spec);
}

TEST_CASE("Decision tree survives a save and load round trip") {
    CheckRoundTrip(ic::ClassifierKind::kDecisionTree, ic::ExperimentSpec{});
}

TEST_CASE("Random forest survives a save and load round trip") {
    ic::ExperimentSpec spec;
    spec.forest.tree_count = 6;
    CheckRoundTrip(ic::ClassifierKind::kRandomForest, spec);
}

TEST_CASE("MLP survives a save and load round trip") {
    ic::ExperimentSpec spec;
    spec.mlp.epochs = 10;
    spec.mlp.hidden_layers = {8, 6};
    CheckRoundTrip(ic::ClassifierKind::kMlp, spec);
}

TEST_CASE("CNN survives a save and load round trip") {
    ic::ExperimentSpec spec;
    spec.cnn.input_size = 8;
    spec.cnn.input_channels = 1;
    spec.cnn.filters_first = 3;
    spec.cnn.filters_second = 4;
    spec.cnn.epochs = 3;

    const std::size_t columns = 64;
    ic::FeatureMatrix matrix;
    matrix.rows = 12;
    matrix.columns = columns;
    matrix.data.resize(matrix.rows * columns);
    matrix.labels.resize(matrix.rows);

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> values(0.0f, 1.0f);
    for (std::size_t i = 0; i < matrix.rows; ++i) {
        for (std::size_t c = 0; c < columns; ++c) {
            matrix.data[i * columns + c] = values(rng);
        }
        matrix.labels[i] = static_cast<int>(i % 2);
    }

    spec.classifier_kind = ic::ClassifierKind::kCnn;
    std::unique_ptr<ic::Classifier> original = ic::MakeClassifier(spec);
    original->Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    original->Serialise(buffer);

    std::unique_ptr<ic::Classifier> restored = ic::MakeClassifier(spec);
    REQUIRE(restored->Deserialise(buffer));

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        CHECK(original->Predict(matrix.Row(row), columns).label ==
              restored->Predict(matrix.Row(row), columns).label);
    }
}

TEST_CASE("A manifest round-trips through JSON") {
    ic::ModelManifest manifest;
    manifest.name = "my model";
    manifest.classifier = "Random forest";
    manifest.features = "HOG";
    manifest.dataset = "shapes";
    manifest.class_names = {"circle", "square"};
    manifest.accuracy = 0.875f;
    manifest.macro_f1 = 0.86f;
    manifest.input_size = 48;
    manifest.grayscale = true;
    manifest.feature_count = 324;
    manifest.created = "2026-09-21 12:00";
    manifest.weights_file = "my model.bin";
    manifest.weights_bytes = 4096;

    ic::ModelManifest restored;
    REQUIRE(ic::FromJson(ic::ToJson(manifest), restored));

    CHECK(restored.name == manifest.name);
    CHECK(restored.classifier == manifest.classifier);
    CHECK(restored.features == manifest.features);
    CHECK(restored.class_names == manifest.class_names);
    CHECK(restored.accuracy == Catch::Approx(manifest.accuracy));
    CHECK(restored.input_size == 48);
    CHECK(restored.grayscale);
    CHECK(restored.feature_count == 324);
    CHECK(restored.weights_bytes == 4096);
}

TEST_CASE("Saving writes both files and listing finds the model") {
    TempDir dir;

    const ic::FeatureMatrix matrix = MakeProblem(20, 4, 2);
    ic::ExperimentSpec spec;
    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);
    manifest.features = ic::FeatureKindName(spec.feature_kind);
    manifest.class_names = {"a", "b"};
    manifest.accuracy = 0.9f;

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "first", *model, manifest, &error));

    CHECK(std::filesystem::exists(dir.Path() / "first.json"));
    CHECK(std::filesystem::exists(dir.Path() / "first.bin"));

    const std::vector<ic::SavedModel> listed = ic::ListModels(dir.Path());
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].manifest.name == "first");
    CHECK(listed[0].manifest.weights_bytes > 0);
}

TEST_CASE("A saved model loads back and predicts identically") {
    TempDir dir;

    const ic::FeatureMatrix matrix = MakeProblem(24, 5, 3);
    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kNaiveBayes;

    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);
    manifest.features = ic::FeatureKindName(spec.feature_kind);

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "bayes", *model, manifest, &error));

    ic::ModelManifest loaded_manifest;
    std::unique_ptr<ic::Classifier> loaded;
    REQUIRE(ic::LoadModel(dir.Path() / "bayes.json", loaded_manifest, loaded, &error));

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        CHECK(model->Predict(matrix.Row(row), matrix.columns).label ==
              loaded->Predict(matrix.Row(row), matrix.columns).label);
    }
}

TEST_CASE("Deleting a model removes both files") {
    TempDir dir;

    const ic::FeatureMatrix matrix = MakeProblem(12, 3, 2);
    ic::ExperimentSpec spec;
    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "doomed", *model, manifest, &error));

    const std::vector<ic::SavedModel> listed = ic::ListModels(dir.Path());
    REQUIRE(listed.size() == 1);

    REQUIRE(ic::DeleteModel(listed[0], &error));
    CHECK_FALSE(std::filesystem::exists(dir.Path() / "doomed.json"));
    CHECK_FALSE(std::filesystem::exists(dir.Path() / "doomed.bin"));
    CHECK(ic::ListModels(dir.Path()).empty());
}

TEST_CASE("Loading a truncated weights file fails instead of returning a broken model") {
    TempDir dir;

    const ic::FeatureMatrix matrix = MakeProblem(16, 4, 2);
    ic::ExperimentSpec spec;
    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "cut", *model, manifest, &error));

    std::filesystem::resize_file(dir.Path() / "cut.bin", 8);

    ic::ModelManifest loaded_manifest;
    std::unique_ptr<ic::Classifier> loaded;
    CHECK_FALSE(ic::LoadModel(dir.Path() / "cut.json", loaded_manifest, loaded, &error));
    CHECK_FALSE(error.empty());
}

namespace {

ic::Dataset MakeImageDataset(std::size_t count, int size, int classes) {
    ic::Dataset dataset;
    for (int c = 0; c < classes; ++c) {
        dataset.class_names.push_back("class" + std::to_string(c));
    }

    std::mt19937 rng(11);
    std::uniform_int_distribution<int> noise(0, 60);
    for (std::size_t i = 0; i < count; ++i) {
        ic::Sample sample;
        sample.label = static_cast<int>(i % static_cast<std::size_t>(classes));
        sample.image.width = size;
        sample.image.height = size;
        sample.image.channels = 1;
        sample.image.pixels.resize(static_cast<std::size_t>(size * size));
        // Each class brightens a different band of rows, so PCA has structure to find.
        for (int y = 0; y < size; ++y) {
            const bool band = y * classes / size == sample.label;
            for (int x = 0; x < size; ++x) {
                sample.image.pixels[static_cast<std::size_t>(y * size + x)] =
                    static_cast<std::uint8_t>((band ? 150 : 40) + noise(rng));
            }
        }
        dataset.samples.push_back(std::move(sample));
    }
    return dataset;
}

}  // namespace

TEST_CASE("A PCA model keeps its basis and classifies new images identically after loading") {
    TempDir dir;

    const ic::Dataset dataset = MakeImageDataset(60, 12, 3);
    ic::PreprocessSpec preprocess;
    preprocess.size = 12;
    preprocess.grayscale = true;
    preprocess.equalize = true;

    ic::PcaParams params;
    params.components = 6;
    ic::PcaExtractor extractor(preprocess, params);
    std::vector<std::size_t> rows(dataset.samples.size());
    std::iota(rows.begin(), rows.end(), 0);
    extractor.Fit(dataset, rows);

    const ic::FeatureMatrix matrix = ic::ExtractAll(dataset, extractor);
    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 3, ic::TrainingContext{});

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);
    manifest.features = ic::FeatureKindName(ic::FeatureKind::kPca);
    manifest.input_size = preprocess.size;
    manifest.grayscale = preprocess.grayscale;
    manifest.equalize = preprocess.equalize;

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "pca", *model, manifest, &error, &extractor));
    CHECK(std::filesystem::exists(dir.Path() / "pca.features.bin"));

    ic::ModelManifest loaded_manifest;
    std::unique_ptr<ic::Classifier> loaded;
    std::unique_ptr<ic::FeatureExtractor> loaded_extractor;
    REQUIRE(ic::LoadModel(dir.Path() / "pca.json", loaded_manifest, loaded, &error,
                          &loaded_extractor));
    REQUIRE(loaded_extractor);
    CHECK(loaded_manifest.equalize);
    CHECK(loaded_extractor->OutputSize() == 6);

    // Fresh images the basis never saw, pushed through the full path a GUI click takes.
    const ic::Dataset unseen = MakeImageDataset(9, 20, 3);
    const ic::PreprocessSpec restored = ic::ManifestPreprocess(loaded_manifest);
    for (const ic::Sample& sample : unseen.samples) {
        const ic::Image prepared = ic::ApplyPreprocess(sample.image, restored);
        const std::vector<float> expected = extractor.Transform(prepared);
        const std::vector<float> actual = loaded_extractor->Transform(prepared);
        REQUIRE(actual.size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(actual[i] == expected[i]);
        }
        CHECK(loaded->Predict(actual.data(), actual.size()).label ==
              model->Predict(expected.data(), expected.size()).label);
    }

    const std::vector<ic::SavedModel> listed = ic::ListModels(dir.Path());
    REQUIRE(listed.size() == 1);
    REQUIRE(ic::DeleteModel(listed[0], &error));
    CHECK_FALSE(std::filesystem::exists(dir.Path() / "pca.features.bin"));
}

TEST_CASE("A PCA model without its saved basis refuses to load") {
    TempDir dir;

    const ic::FeatureMatrix matrix = MakeProblem(12, 4, 2);
    ic::ExperimentSpec spec;
    std::unique_ptr<ic::Classifier> model = ic::MakeClassifier(spec);
    model->Fit(matrix, AllRows(matrix), 2, ic::TrainingContext{});

    // Saved the way models were before the basis was stored: no extractor given.
    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(spec.classifier_kind);
    manifest.features = ic::FeatureKindName(ic::FeatureKind::kPca);

    std::string error;
    REQUIRE(ic::SaveModel(dir.Path(), "old", *model, manifest, &error));

    ic::ModelManifest loaded_manifest;
    std::unique_ptr<ic::Classifier> loaded;
    std::unique_ptr<ic::FeatureExtractor> loaded_extractor;
    CHECK_FALSE(ic::LoadModel(dir.Path() / "old.json", loaded_manifest, loaded, &error,
                              &loaded_extractor));
    CHECK_FALSE(error.empty());
    CHECK_FALSE(loaded_extractor);
}

TEST_CASE("Classifier and feature names map back to their enum values") {
    for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
        bool found = false;
        CHECK(ic::ClassifierKindFromName(ic::ClassifierKindName(kind), &found) == kind);
        CHECK(found);
    }
    for (ic::FeatureKind kind : ic::kAllFeatureKinds) {
        bool found = false;
        CHECK(ic::FeatureKindFromName(ic::FeatureKindName(kind), &found) == kind);
        CHECK(found);
    }

    bool found = true;
    ic::ClassifierKindFromName("not a classifier", &found);
    CHECK_FALSE(found);
}
