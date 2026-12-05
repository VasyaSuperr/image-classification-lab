// Runs one combination or all of them and measures the result.
#pragma once

#include "ic/classifier.h"
#include "ic/dataset.h"
#include "ic/features.h"
#include "ic/metrics.h"
#include "ic/mlp.h"
#include "ic/augment.h"
#include "ic/cnn.h"
#include "ic/naive_bayes.h"
#include "ic/pca.h"
#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/tree.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ic {
enum class ClassifierKind {
    kKnn,
    kNearestCentroid,
    kNaiveBayes,
    kSoftmax,
    kMlp,
    kSvm,
    kDecisionTree,
    kRandomForest,
    kCnn,
};

extern const ClassifierKind kAllClassifierKinds[9];

const char* ClassifierKindName(ClassifierKind kind);

// what to run: features, classifier, parameters, split
struct ExperimentSpec {
    FeatureKind feature_kind = FeatureKind::kRawPixels;
    ClassifierKind classifier_kind = ClassifierKind::kKnn;
    KnnParams knn;
    CentroidParams centroid;
    NaiveBayesParams naive_bayes;
    SoftmaxParams softmax;
    MlpParams mlp;
    SvmParams svm;
    TreeParams tree;
    ForestParams forest;
    PcaParams pca;
    CnnParams cnn;
    AugmentSpec augment;
    int hog_cell_size = kHogCellSize;
    float test_fraction = 0.25f;
    std::uint32_t seed = 42;
    int fold_count = 0;
    std::size_t fixed_test_from = 0;
    int thread_count = 1;
};

// a test image the model got wrong
struct Misclassification {
    std::size_t sample_index = 0;
    int actual = 0;
    int predicted = 0;
    float confidence = 0.0f;
};

// metrics, timings and the trained model
struct ExperimentResult {
    EvaluationResult evaluation;
    double fit_milliseconds = 0.0;
    double predict_milliseconds = 0.0;
    std::size_t model_bytes = 0;
    std::size_t train_count = 0;
    std::size_t test_count = 0;

    float accuracy_mean = 0.0f;
    float accuracy_stddev = 0.0f;
    int folds_run = 0;

    std::string error;

    std::shared_ptr<Classifier> model;
    std::shared_ptr<FeatureExtractor> extractor;
    std::vector<std::size_t> model_train_rows;
    std::vector<std::size_t> model_test_rows;

    std::vector<Misclassification> mistakes;

    // every tested row and the class predicted for it, all folds in order
    std::vector<std::size_t> tested_rows;
    std::vector<int> tested_predicted;

    bool Ok() const { return error.empty(); }
    bool CrossValidated() const { return folds_run > 1; }
};

std::unique_ptr<Classifier> MakeClassifier(const ExperimentSpec& spec);

// split, extract, train, predict, score
ExperimentResult RunExperiment(const Dataset& dataset, const PreprocessSpec& preprocess,
                               const ExperimentSpec& spec,
                               const TrainingContext& context = {});

struct BenchmarkRow {
    FeatureKind feature_kind = FeatureKind::kRawPixels;
    ClassifierKind classifier_kind = ClassifierKind::kKnn;
    ExperimentResult result;
};

// every classifier on every representation
std::vector<BenchmarkRow> RunBenchmark(const Dataset& dataset,
                                       const PreprocessSpec& preprocess,
                                       const ExperimentSpec& base,
                                       const TrainingContext& context = {});

std::string BenchmarkToCsv(const std::vector<BenchmarkRow>& rows);

struct ScalingRow {
    int thread_count = 0;
    double total_milliseconds = 0.0;
    float speedup = 1.0f;
    float accuracy = 0.0f;
};

// the same run with different thread counts
std::vector<ScalingRow> MeasureScaling(const Dataset& dataset, const PreprocessSpec& preprocess,
                                       const ExperimentSpec& spec,
                                       const std::vector<int>& thread_counts);

std::string ScalingToCsv(const std::vector<ScalingRow>& rows);

struct DeviceRow {
    ClassifierKind classifier_kind = ClassifierKind::kKnn;
    FeatureKind feature_kind = FeatureKind::kRawPixels;
    double cpu_milliseconds = 0.0;
    double gpu_milliseconds = 0.0;
    double cpu_predict_milliseconds = 0.0;
    double gpu_predict_milliseconds = 0.0;
    float speedup = 1.0f;
    float cpu_accuracy = 0.0f;
    float gpu_accuracy = 0.0f;

    float TotalSpeedup() const {
        return gpu_milliseconds > 0.0
                   ? static_cast<float>(cpu_milliseconds / gpu_milliseconds)
                   : 1.0f;
    }

    float AccuracyDelta() const { return gpu_accuracy - cpu_accuracy; }
};

// the same run on the CPU and on the GPU
std::vector<DeviceRow> MeasureDevices(const Dataset& dataset, const PreprocessSpec& preprocess,
                                      const ExperimentSpec& base,
                                      const std::vector<ClassifierKind>& classifiers);

std::string DevicesToCsv(const std::vector<DeviceRow>& rows);

}
