// The experiment itself: split, features, training, scoring.
#include "ic/experiment.h"

#include "ic/augment.h"
#include "ic/gpu.h"
#include "ic/parallel.h"
#include "ic/split.h"

#include <algorithm>
#include <chrono>
#include <random>
#include <cmath>
#include <sstream>
#include "common_types.h"

namespace ic {
namespace {
double MillisecondsSince(std::chrono::steady_clock::time_point start) {
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

struct FoldOutcome {
    std::vector<int> actual;
    std::vector<int> predicted;
    std::vector<Misclassification> mistakes;
    double fit_milliseconds = 0.0;
    double predict_milliseconds = 0.0;
    Index model_bytes = 0;
    std::shared_ptr<Classifier> model;
};

// навчання на одній частині, перевірка на іншій, замір часу обох етапів
FoldOutcome RunFold(const FeatureMatrix& matrix, const Split& split, Index class_count,
                    const ExperimentSpec& spec, const TrainingContext& context) {
    FoldOutcome outcome;

    std::shared_ptr<Classifier> classifier = MakeClassifier(spec);
    outcome.model = classifier;

    const auto fit_start = std::chrono::steady_clock::now();
    classifier->Fit(matrix, split.train, class_count, context);
    outcome.fit_milliseconds = MillisecondsSince(fit_start);

    outcome.actual.resize(split.test.size());
    outcome.predicted.resize(split.test.size());

    const auto predict_start = std::chrono::steady_clock::now();
    const std::vector<Prediction> predictions =
        classifier->PredictBatch(matrix, split.test, spec.thread_count, context);
    outcome.predict_milliseconds = MillisecondsSince(predict_start);

    for (Index i = 0; i < split.test.size() && i < predictions.size(); ++i) {
        const Index row = split.test[i];
        const Prediction& prediction = predictions[i];
        outcome.actual[i] = matrix.labels[row];
        outcome.predicted[i] = prediction.label;
        if (prediction.label != matrix.labels[row]) {
            Misclassification mistake;
            mistake.sample_index = row;
            mistake.actual = matrix.labels[row];
            mistake.predicted = prediction.label;
            if (AsIndex(prediction.label) < prediction.scores.size()) {
                mistake.confidence =
                    prediction.scores[AsIndex(prediction.label)];
            }
            outcome.mistakes.push_back(mistake);
        }
    }
    outcome.model_bytes = classifier->ModelSizeBytes();

    return outcome;
}

// додаткові копії лише для навчальних рядків
void AppendAugmentedRows(const Dataset& dataset, const FeatureExtractor& extractor,
                         const AugmentSpec& spec, int thread_count, FeatureMatrix& matrix,
                         Split& split) {
    const Index original_rows = matrix.rows;
    const Index source_count = split.train.size();
    const Index copies = AsIndex(std::max(1, spec.copies));
    const Index extra = source_count * copies;
    if (extra == 0 || matrix.columns == 0) {
        return;
    }

    matrix.data.resize((original_rows + extra) * matrix.columns, 0.0f);
    matrix.labels.resize(original_rows + extra, 0);
    matrix.rows = original_rows + extra;

    ParallelFor(
        extra,
        [&](Index index) {
            const Index source = split.train[index / copies];
            std::mt19937 rng(spec.seed + static_cast<std::uint32_t>(index) * 2654435761u);

            const Image variant = AugmentOnce(dataset.samples[source].image, spec, rng);
            const FloatVec features = extractor.Transform(variant);

            const Index row = original_rows + index;
            const Index count = std::min(features.size(), matrix.columns);
            std::copy_n(features.begin(), count, matrix.data.begin() + row * matrix.columns);
            matrix.labels[row] = dataset.samples[source].label;
        },
        thread_count);

    split.train.reserve(split.train.size() + extra);
    for (const Index index : Indices(extra)) {
        split.train.push_back(original_rows + index);
    }
}

}

const ClassifierKind kAllClassifierKinds[9] = {
    ClassifierKind::kKnn,          ClassifierKind::kNearestCentroid,
    ClassifierKind::kNaiveBayes,   ClassifierKind::kSoftmax,
    ClassifierKind::kSvm,          ClassifierKind::kDecisionTree,
    ClassifierKind::kRandomForest, ClassifierKind::kMlp,
    ClassifierKind::kCnn,
};

const char* ClassifierKindName(ClassifierKind kind) {
    switch (kind) {
        case ClassifierKind::kKnn:
            return "k-NN";
        case ClassifierKind::kNearestCentroid:
            return "Nearest centroid";
        case ClassifierKind::kNaiveBayes:
            return "Naive Bayes";
        case ClassifierKind::kSoftmax:
            return "Softmax";
        case ClassifierKind::kMlp:
            return "MLP";
        case ClassifierKind::kSvm:
            return "Linear SVM";
        case ClassifierKind::kDecisionTree:
            return "Decision tree";
        case ClassifierKind::kRandomForest:
            return "Random forest";
        case ClassifierKind::kCnn:
            return "CNN";
    }
    return "Unknown";
}

std::unique_ptr<Classifier> MakeClassifier(const ExperimentSpec& spec) {
    switch (spec.classifier_kind) {
        case ClassifierKind::kNearestCentroid:
            return std::make_unique<NearestCentroidClassifier>(spec.centroid);
        case ClassifierKind::kNaiveBayes:
            return std::make_unique<NaiveBayesClassifier>(spec.naive_bayes);
        case ClassifierKind::kSoftmax:
            return std::make_unique<SoftmaxClassifier>(spec.softmax);
        case ClassifierKind::kMlp:
            return std::make_unique<MlpClassifier>(spec.mlp);
        case ClassifierKind::kSvm:
            return std::make_unique<SvmClassifier>(spec.svm);
        case ClassifierKind::kDecisionTree:
            return std::make_unique<DecisionTreeClassifier>(spec.tree);
        case ClassifierKind::kRandomForest:
            return std::make_unique<RandomForestClassifier>(spec.forest);
        case ClassifierKind::kCnn:
            return std::make_unique<CnnClassifier>(spec.cnn);
        case ClassifierKind::kKnn:
            break;
    }
    return std::make_unique<KnnClassifier>(spec.knn);
}

// відкладена вибірка, k-кратна перевірка або фіксований тестовий набір
ExperimentResult RunExperiment(const Dataset& dataset, const PreprocessSpec& preprocess,
                               const ExperimentSpec& spec, const TrainingContext& context) {
    ExperimentResult result;
    ExperimentSpec effective = spec;
    effective.forest.thread_count = spec.thread_count;

    if (spec.classifier_kind == ClassifierKind::kCnn) {
        effective.feature_kind = FeatureKind::kRawPixels;
        effective.cnn.input_size = preprocess.size;
        effective.cnn.input_channels = preprocess.Channels();
    }

    if (dataset.Empty()) {
        result.error = "no dataset loaded";
        return result;
    }
    if (dataset.ClassCount() < 2) {
        result.error = "need at least two classes";
        return result;
    }

    std::vector<int> labels;
    labels.reserve(dataset.samples.size());
    for (const Sample& sample : dataset.samples) {
        labels.push_back(sample.label);
    }

    std::vector<Split> splits;
    if (spec.fixed_test_from > 0) {
        if (spec.fixed_test_from >= dataset.samples.size()) {
            result.error = "the fixed test set is empty";
            return result;
        }
        Split fixed;
        for (const Index i : Indices(dataset.samples.size())) {
            (i < spec.fixed_test_from ? fixed.train : fixed.test).push_back(i);
        }
        splits.push_back(std::move(fixed));
    } else if (spec.fold_count > 1) {
        const auto folds = StratifiedFolds(labels, spec.fold_count, spec.seed);
        for (const Index i : Indices(folds.size())) {
            splits.push_back(SplitForFold(folds, i));
        }
    } else {
        splits.push_back(StratifiedSplit(labels, spec.test_fraction, spec.seed));
    }

    const auto build_extractor = [&]() -> std::unique_ptr<FeatureExtractor> {
        if (effective.feature_kind == FeatureKind::kPca) {
            PcaParams pca = spec.pca;
            pca.thread_count = spec.thread_count;
            return std::make_unique<PcaExtractor>(preprocess, pca);
        }
        return MakeExtractor(effective.feature_kind, preprocess, spec.hog_cell_size);
    };

    std::shared_ptr<FeatureExtractor> shared_extractor;
    FeatureMatrix shared_matrix;
    const bool refit_per_fold = build_extractor()->RequiresFit();

    if (!refit_per_fold) {
        shared_extractor = build_extractor();
        shared_matrix = ExtractAll(dataset, *shared_extractor, spec.thread_count);
        if (shared_matrix.Empty()) {
            result.error = "feature extraction produced nothing";
            return result;
        }
    }

    std::vector<int> all_actual;
    std::vector<int> all_predicted;
    FloatVec fold_accuracies;

    for (const Split& split : splits) {
        if (split.train.empty() || split.test.empty()) {
            continue;
        }
        if (context.Cancelled()) {
            result.error = "cancelled";
            return result;
        }

        FeatureMatrix fold_matrix;
        std::shared_ptr<FeatureExtractor> fold_extractor;
        if (refit_per_fold) {
            fold_extractor = build_extractor();
            fold_extractor->Fit(dataset, split.train);
            fold_matrix = ExtractAll(dataset, *fold_extractor, spec.thread_count);
        }
        const FeatureMatrix& matrix = refit_per_fold ? fold_matrix : shared_matrix;
        if (matrix.Empty()) {
            result.error = "feature extraction produced nothing";
            return result;
        }

        FeatureMatrix augmented;
        Split augmented_split;
        const FeatureMatrix* used = &matrix;
        const Split* used_split = &split;

        if (spec.augment.enabled && spec.augment.copies > 0) {
            const FeatureExtractor& extractor =
                refit_per_fold ? *fold_extractor : *shared_extractor;

            augmented = matrix;
            augmented_split = split;
            AppendAugmentedRows(dataset, extractor, spec.augment, spec.thread_count,
                                augmented, augmented_split);

            used = &augmented;
            used_split = &augmented_split;
        }

        const float fold_share = 1.0f / AsFloat(splits.size());
        TrainingContext fold_context = context;
        fold_context.progress_from =
            context.progress_from +
            context.progress_span * fold_share * AsFloat(fold_accuracies.size());
        fold_context.progress_span = context.progress_span * fold_share * 0.5f;

        const FoldOutcome outcome =
            RunFold(*used, *used_split, dataset.ClassCount(), effective, fold_context);

        result.fit_milliseconds += outcome.fit_milliseconds;
        result.predict_milliseconds += outcome.predict_milliseconds;
        result.model_bytes = outcome.model_bytes;
        result.model = outcome.model;
        result.mistakes.insert(result.mistakes.end(), outcome.mistakes.begin(),
                               outcome.mistakes.end());
        result.extractor = refit_per_fold ? fold_extractor : shared_extractor;
        result.model_train_rows = split.train;
        result.model_test_rows = split.test;
        result.train_count += used_split->train.size();
        result.test_count += used_split->test.size();

        const EvaluationResult fold_evaluation =
            Evaluate(outcome.actual, outcome.predicted, dataset.ClassCount());
        fold_accuracies.push_back(fold_evaluation.accuracy);

        result.tested_rows.insert(result.tested_rows.end(), split.test.begin(), split.test.end());
        result.tested_predicted.insert(result.tested_predicted.end(), outcome.predicted.begin(),
                                       outcome.predicted.end());

        all_actual.insert(all_actual.end(), outcome.actual.begin(), outcome.actual.end());
        all_predicted.insert(all_predicted.end(), outcome.predicted.begin(),
                             outcome.predicted.end());

        context.Report(AsFloat(fold_accuracies.size()) /
                       AsFloat(splits.size()));
    }

    if (all_actual.empty()) {
        result.error = "split left one side empty";
        return result;
    }

    result.evaluation = Evaluate(all_actual, all_predicted, dataset.ClassCount());
    result.folds_run = static_cast<int>(fold_accuracies.size());

    float sum = 0.0f;
    for (float accuracy : fold_accuracies) {
        sum += accuracy;
    }
    result.accuracy_mean = sum / AsFloat(fold_accuracies.size());

    float variance = 0.0f;
    for (float accuracy : fold_accuracies) {
        const float diff = accuracy - result.accuracy_mean;
        variance += diff * diff;
    }
    result.accuracy_stddev = std::sqrt(variance / AsFloat(fold_accuracies.size()));

    return result;
}

// згорткова мережа працює лише з необробленими пікселями
std::vector<BenchmarkRow> RunBenchmark(const Dataset& dataset,
                                       const PreprocessSpec& preprocess,
                                       const ExperimentSpec& base,
                                       const TrainingContext& context) {
    std::vector<BenchmarkRow> rows;
    const float total = AsFloat(std::size(kAllFeatureKinds) * std::size(kAllClassifierKinds) -
                                           (std::size(kAllFeatureKinds) - 1));
    float done = 0.0f;

    for (FeatureKind feature : kAllFeatureKinds) {
        for (ClassifierKind classifier : kAllClassifierKinds) {
            if (context.Cancelled()) {
                return rows;
            }

            ExperimentSpec spec = base;
            spec.feature_kind = feature;
            spec.classifier_kind = classifier;

            BenchmarkRow row;
            row.feature_kind = feature;
            row.classifier_kind = classifier;
            if (classifier == ClassifierKind::kCnn && feature != FeatureKind::kRawPixels) {
                continue;
            }

            TrainingContext inner;
            inner.cancelled = context.cancelled;
            inner.progress = context.progress;
            inner.progress_from = context.progress_from + context.progress_span * done / total;
            inner.progress_span = context.progress_span / total;

            row.result = RunExperiment(dataset, preprocess, spec, inner);
            if (context.Cancelled()) {
                return rows;
            }
            rows.push_back(std::move(row));

            done += 1.0f;
            context.Report(done / total);
        }
    }

    return rows;
}

std::string BenchmarkToCsv(const std::vector<BenchmarkRow>& rows) {
    std::ostringstream out;
    out << "features,classifier,accuracy,macro_f1,accuracy_mean,accuracy_stddev,"
           "fit_ms,predict_ms,model_kb,train,test\n";

    for (const BenchmarkRow& row : rows) {
        out << FeatureKindName(row.feature_kind) << ','
            << ClassifierKindName(row.classifier_kind) << ',';

        if (!row.result.Ok()) {
            out << "error,,,,,,,," << row.result.error << '\n';
            continue;
        }

        out << row.result.evaluation.accuracy << ',' << row.result.evaluation.MacroF1() << ','
            << row.result.accuracy_mean << ',' << row.result.accuracy_stddev << ','
            << row.result.fit_milliseconds << ',' << row.result.predict_milliseconds << ','
            << static_cast<double>(row.result.model_bytes) / 1024.0 << ','
            << row.result.train_count << ',' << row.result.test_count << '\n';
    }

    return out.str();
}

}

namespace ic {
std::vector<ScalingRow> MeasureScaling(const Dataset& dataset, const PreprocessSpec& preprocess,
                                       const ExperimentSpec& spec,
                                       const std::vector<int>& thread_counts) {
    std::vector<ScalingRow> rows;
    double baseline = 0.0;

    for (int threads : thread_counts) {
        ExperimentSpec attempt = spec;
        attempt.thread_count = threads;

        const auto start = std::chrono::steady_clock::now();
        const ExperimentResult result = RunExperiment(dataset, preprocess, attempt);
        const double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();

        ScalingRow row;
        row.thread_count = threads;
        row.total_milliseconds = elapsed;
        row.accuracy = result.evaluation.accuracy;

        if (baseline <= 0.0) {
            baseline = elapsed;
        }
        row.speedup = elapsed > 0.0 ? AsFloat(baseline / elapsed) : 1.0f;

        rows.push_back(row);
    }

    return rows;
}

// попередній прогрів відеокарти, щоб її запуск не потрапив у замір
std::vector<DeviceRow> MeasureDevices(const Dataset& dataset, const PreprocessSpec& preprocess,
                                      const ExperimentSpec& base,
                                      const std::vector<ClassifierKind>& classifiers) {
    std::vector<DeviceRow> rows;
    const bool was_enabled = GpuEnabled();

    if (GpuStatus().available) {
        const float warmup[4] = {0.0f, 1.0f, 2.0f, 3.0f};
        float discard[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        SetGpuEnabled(true);
        GpuDistanceMatrix(warmup, 2, warmup, 2, 2, DistanceMetric::kEuclidean, discard);
    }

    for (ClassifierKind kind : classifiers) {
        ExperimentSpec spec = base;
        spec.classifier_kind = kind;

        DeviceRow row;
        row.classifier_kind = kind;
        row.feature_kind = spec.feature_kind;

        SetGpuEnabled(false);
        const auto cpu_start = std::chrono::steady_clock::now();
        const ExperimentResult on_cpu = RunExperiment(dataset, preprocess, spec);
        row.cpu_milliseconds = MillisecondsSince(cpu_start);
        row.cpu_predict_milliseconds = on_cpu.predict_milliseconds;
        row.cpu_accuracy = on_cpu.evaluation.accuracy;

        SetGpuEnabled(true);
        const auto gpu_start = std::chrono::steady_clock::now();
        const ExperimentResult on_gpu = RunExperiment(dataset, preprocess, spec);
        row.gpu_milliseconds = MillisecondsSince(gpu_start);
        row.gpu_predict_milliseconds = on_gpu.predict_milliseconds;
        row.gpu_accuracy = on_gpu.evaluation.accuracy;

        row.speedup = row.gpu_predict_milliseconds > 0.0
                          ? AsFloat(row.cpu_predict_milliseconds /
                                               row.gpu_predict_milliseconds)
                          : 1.0f;

        rows.push_back(row);
    }

    SetGpuEnabled(was_enabled);
    return rows;
}

std::string DevicesToCsv(const std::vector<DeviceRow>& rows) {
    std::ostringstream out;
    out << "classifier,features,cpu_total_ms,gpu_total_ms,total_speedup,cpu_predict_ms,"
           "gpu_predict_ms,predict_speedup,cpu_accuracy,gpu_accuracy\n";
    for (const DeviceRow& row : rows) {
        out << ClassifierKindName(row.classifier_kind) << ','
            << FeatureKindName(row.feature_kind) << ',' << row.cpu_milliseconds << ','
            << row.gpu_milliseconds << ',' << row.TotalSpeedup() << ','
            << row.cpu_predict_milliseconds << ',' << row.gpu_predict_milliseconds << ','
            << row.speedup << ',' << row.cpu_accuracy << ',' << row.gpu_accuracy << '\n';
    }
    return out.str();
}

std::string ScalingToCsv(const std::vector<ScalingRow>& rows) {
    std::ostringstream out;
    out << "threads,total_ms,speedup,accuracy\n";
    for (const ScalingRow& row : rows) {
        out << row.thread_count << ',' << row.total_milliseconds << ',' << row.speedup << ','
            << row.accuracy << '\n';
    }
    return out.str();
}

}
