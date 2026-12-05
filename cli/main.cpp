#include "ic/dataset.h"
#include "ic/dataset_cache.h"
#include "ic/dataset_formats.h"
#include "ic/experiment.h"
#include "ic/feature_export.h"
#include "ic/gpu.h"
#include "ic/parallel.h"

#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string dataset;
    std::string csv;
    int size = 32;
    bool grayscale = false;
    bool equalize = false;
    int folds = 0;
    int k = 3;
    std::uint32_t seed = 42;
    int threads = 0;
    bool scaling = false;
    std::size_t limit = 0;
    std::string export_features;
    std::string features_kind;
    bool no_cache = false;
    int augment = 0;
    bool no_gpu = false;
    bool devices = false;
    std::string test;
    std::string classifier;
    int epochs = 0;
    float learning_rate = 0.0f;
    int batch = 0;
    int filters_first = 0;
    int filters_second = 0;
    float momentum = -1.0f;
    int hidden = -1;
    int hog_cell = 0;
    int max_depth = 0;
    int trees = 0;
    int mlp_hidden = 0;
    float smoothing = 0.0f;
    std::uint32_t model_seed = 0;
    bool model_seed_set = false;
    std::string predictions;
};

void PrintUsage() {
    std::cout << "Usage: benchmark <dataset-dir> [options]\n"
              << "  --csv <file>     write the results table as CSV\n"
              << "  --size <n>       input size, default 32\n"
              << "  --grayscale      convert to a single channel\n"
              << "  --equalize       equalise the histogram\n"
              << "  --folds <n>      cross-validate with n folds instead of one split\n"
              << "  --k <n>          neighbours for k-NN, default 3\n"
              << "  --seed <n>       random seed, default 42\n"
              << "  --threads <n>    worker threads, default all cores\n"
              << "  --scaling        measure speedup from one thread up to all cores\n"
              << "  --limit <n>      keep at most n images per class\n"
              << "  --features <s>   raw | hog | colour, for the export below\n"
              << "  --export-features <file>\n"
              << "                   write the feature matrix, labels and folds for an\n"
              << "                   outside cross-check, then exit\n"
              << "  --augment <n>    add n augmented copies of each training image\n"
              << "  --no-cache       always decode from source instead of the cache\n"
              << "  --devices        run every classifier twice, on the processor and on\n"
              << "                   the GPU, and compare the times and the answers\n"
              << "  --no-gpu         never use the GPU, even when one is present\n"
              << "  --test <dir>     train on the whole dataset and test on this one, the\n"
              << "                   way published MNIST and CIFAR-10 figures are measured\n"
              << "  --classifier <s> run one classifier only (knn, centroid, bayes, softmax,\n"
              << "                   svm, tree, forest, mlp, cnn) on --features, and print\n"
              << "                   every epoch\n"
              << "  --epochs <n>     epochs for the gradient models\n"
              << "  --lr <x>         learning rate for the gradient models\n"
              << "  --batch <n>      mini-batch size for the gradient models\n"
              << "  --momentum <x>   momentum for the CNN\n"
              << "  --filters <a,b>  CNN filters in the first and second layer\n"
              << "  --hidden <n>     CNN hidden layer units, 0 for none\n"
              << "  --max-depth <n>  depth limit of the tree and of every forest tree\n"
              << "  --trees <n>      trees in the random forest\n"
              << "  --mlp-hidden <n> MLP hidden layer units\n"
              << "  --smoothing <x>  variance smoothing for naive Bayes\n"
              << "  --hog-cell <n>   HOG cell size in pixels, default 8\n"
              << "  --model-seed <n> seed for weight initialisation, shuffling and tree\n"
              << "                   sampling of every model, default 1\n"
              << "  --predictions <dir>\n"
              << "                   write the class predicted for every test image, one\n"
              << "                   CSV per combination\n";
}

bool ParseOptions(int argc, char** argv, Options& options) {
    if (argc < 2) {
        return false;
    }
    options.dataset = argv[1];

    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        const bool has_value = i + 1 < argc;

        if (flag == "--csv" && has_value) {
            options.csv = argv[++i];
        } else if (flag == "--size" && has_value) {
            options.size = std::atoi(argv[++i]);
        } else if (flag == "--folds" && has_value) {
            options.folds = std::atoi(argv[++i]);
        } else if (flag == "--k" && has_value) {
            options.k = std::atoi(argv[++i]);
        } else if (flag == "--seed" && has_value) {
            options.seed = static_cast<std::uint32_t>(std::atoi(argv[++i]));
        } else if (flag == "--threads" && has_value) {
            options.threads = std::atoi(argv[++i]);
        } else if (flag == "--export-features" && has_value) {
            options.export_features = argv[++i];
        } else if (flag == "--features" && has_value) {
            options.features_kind = argv[++i];
        } else if (flag == "--limit" && has_value) {
            options.limit = static_cast<std::size_t>(std::atoi(argv[++i]));
        } else if (flag == "--augment" && has_value) {
            options.augment = std::atoi(argv[++i]);
        } else if (flag == "--test" && has_value) {
            options.test = argv[++i];
        } else if (flag == "--classifier" && has_value) {
            options.classifier = argv[++i];
        } else if (flag == "--epochs" && has_value) {
            options.epochs = std::atoi(argv[++i]);
        } else if (flag == "--lr" && has_value) {
            options.learning_rate = static_cast<float>(std::atof(argv[++i]));
        } else if (flag == "--batch" && has_value) {
            options.batch = std::atoi(argv[++i]);
        } else if (flag == "--hidden" && has_value) {
            options.hidden = std::atoi(argv[++i]);
        } else if (flag == "--momentum" && has_value) {
            options.momentum = static_cast<float>(std::atof(argv[++i]));
        } else if (flag == "--filters" && has_value) {
            const std::string value = argv[++i];
            const std::size_t comma = value.find(',');
            options.filters_first = std::atoi(value.substr(0, comma).c_str());
            options.filters_second =
                comma == std::string::npos ? options.filters_first
                                           : std::atoi(value.substr(comma + 1).c_str());
        } else if (flag == "--max-depth" && has_value) {
            options.max_depth = std::atoi(argv[++i]);
        } else if (flag == "--trees" && has_value) {
            options.trees = std::atoi(argv[++i]);
        } else if (flag == "--mlp-hidden" && has_value) {
            options.mlp_hidden = std::atoi(argv[++i]);
        } else if (flag == "--smoothing" && has_value) {
            options.smoothing = static_cast<float>(std::atof(argv[++i]));
        } else if (flag == "--hog-cell" && has_value) {
            options.hog_cell = std::atoi(argv[++i]);
        } else if (flag == "--model-seed" && has_value) {
            options.model_seed = static_cast<std::uint32_t>(std::atoi(argv[++i]));
            options.model_seed_set = true;
        } else if (flag == "--predictions" && has_value) {
            options.predictions = argv[++i];
        } else if (flag == "--no-cache") {
            options.no_cache = true;
        } else if (flag == "--no-gpu") {
            options.no_gpu = true;
        } else if (flag == "--devices") {
            options.devices = true;
        } else if (flag == "--scaling") {
            options.scaling = true;
        } else if (flag == "--grayscale") {
            options.grayscale = true;
        } else if (flag == "--equalize") {
            options.equalize = true;
        } else {
            std::cerr << "unknown option: " << flag << "\n";
            return false;
        }
    }

    return true;
}

ic::FeatureKind FeatureKindFromFlag(const std::string& flag) {
    if (flag == "hog") {
        return ic::FeatureKind::kHog;
    }
    if (flag == "colour" || flag == "color") {
        return ic::FeatureKind::kColorHistogram;
    }
    if (flag == "pca") {
        return ic::FeatureKind::kPca;
    }
    return ic::FeatureKind::kRawPixels;
}

bool ClassifierKindFromFlag(const std::string& flag, ic::ClassifierKind& kind) {
    static const std::pair<const char*, ic::ClassifierKind> kNames[] = {
        {"knn", ic::ClassifierKind::kKnn},
        {"centroid", ic::ClassifierKind::kNearestCentroid},
        {"bayes", ic::ClassifierKind::kNaiveBayes},
        {"softmax", ic::ClassifierKind::kSoftmax},
        {"svm", ic::ClassifierKind::kSvm},
        {"tree", ic::ClassifierKind::kDecisionTree},
        {"forest", ic::ClassifierKind::kRandomForest},
        {"mlp", ic::ClassifierKind::kMlp},
        {"cnn", ic::ClassifierKind::kCnn},
    };
    for (const auto& [name, value] : kNames) {
        if (flag == name) {
            kind = value;
            return true;
        }
    }
    return false;
}

// Training parameters given on the command line override the defaults of whichever
// gradient model runs; the rest keep their own.
void ApplyTrainingOverrides(const Options& options, ic::ExperimentSpec& spec) {
    if (options.epochs > 0) {
        spec.softmax.epochs = spec.svm.epochs = spec.mlp.epochs = spec.cnn.epochs =
            options.epochs;
    }
    if (options.learning_rate > 0.0f) {
        spec.softmax.learning_rate = spec.svm.learning_rate = spec.mlp.learning_rate =
            spec.cnn.learning_rate = options.learning_rate;
    }
    if (options.batch > 0) {
        spec.softmax.batch_size = spec.svm.batch_size = spec.mlp.batch_size =
            spec.cnn.batch_size = options.batch;
    }
    if (options.momentum >= 0.0f) {
        spec.cnn.momentum = options.momentum;
    }
    if (options.hidden >= 0) {
        spec.cnn.hidden = options.hidden;
    }
    if (options.filters_first > 0) {
        spec.cnn.filters_first = options.filters_first;
        spec.cnn.filters_second = options.filters_second;
    }
    if (options.hog_cell > 0) {
        spec.hog_cell_size = options.hog_cell;
    }
    if (options.max_depth > 0) {
        spec.tree.max_depth = spec.forest.tree.max_depth = options.max_depth;
    }
    if (options.trees > 0) {
        spec.forest.tree_count = options.trees;
    }
    if (options.mlp_hidden > 0) {
        spec.mlp.hidden_layers = {options.mlp_hidden};
    }
    if (options.smoothing > 0.0f) {
        spec.naive_bayes.variance_smoothing = options.smoothing;
    }
    if (options.model_seed_set) {
        spec.softmax.seed = spec.svm.seed = spec.mlp.seed = spec.cnn.seed = spec.tree.seed =
            spec.forest.seed = options.model_seed;
    }
}

std::string FileNamePart(const char* name) {
    std::string part;
    for (const char* c = name; *c != '\0'; ++c) {
        const unsigned char ch = static_cast<unsigned char>(*c);
        part += std::isalnum(ch) ? static_cast<char>(std::tolower(ch)) : '_';
    }
    return part;
}

// one line per test image: its position in the test set, true class, predicted class
bool WritePredictions(const std::string& directory, const ic::Dataset& dataset,
                      std::size_t first_test_row, ic::FeatureKind feature_kind,
                      ic::ClassifierKind classifier_kind, const ic::ExperimentResult& result) {
    if (directory.empty() || !result.Ok()) {
        return true;
    }
    const std::string path = directory + "/" + FileNamePart(ic::FeatureKindName(feature_kind)) +
                             "__" + FileNamePart(ic::ClassifierKindName(classifier_kind)) +
                             ".csv";
    std::ofstream file(path);
    if (!file) {
        std::cerr << "error: cannot write " << path << "\n";
        return false;
    }
    file << "test_index,actual,predicted\n";
    for (std::size_t i = 0; i < result.tested_rows.size(); ++i) {
        const std::size_t row = result.tested_rows[i];
        file << (row - std::min(row, first_test_row)) << ',' << dataset.samples[row].label << ','
             << result.tested_predicted[i] << '\n';
    }
    return true;
}

int RunSingle(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess,
              ic::ExperimentSpec spec, const std::string& csv, const std::string& predictions) {
    ic::TrainingContext context;
    const auto started = std::chrono::steady_clock::now();
    context.on_epoch = [started](const ic::EpochUpdate& update) {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << "  epoch " << std::setw(3) << update.epoch << "/" << update.total_epochs
                  << "  loss " << std::fixed << std::setprecision(4) << update.loss
                  << "  train " << std::setprecision(3) << update.train_accuracy << "  "
                  << std::setprecision(0) << seconds << " s" << std::endl;
    };

    std::cout << ic::ClassifierKindName(spec.classifier_kind) << " on "
              << ic::FeatureKindName(spec.classifier_kind == ic::ClassifierKind::kCnn
                                         ? ic::FeatureKind::kRawPixels
                                         : spec.feature_kind)
              << "\n";

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec, context);
    if (!result.Ok()) {
        std::cerr << "error: " << result.error << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(4) << "\naccuracy  "
              << result.evaluation.accuracy << "\nmacro F1  " << result.evaluation.MacroF1()
              << std::setprecision(1) << "\nfit       " << result.fit_milliseconds / 1000.0
              << " s\npredict   " << result.predict_milliseconds << " ms\nmodel     "
              << static_cast<double>(result.model_bytes) / 1024.0 << " KB\ntrain     "
              << result.train_count << " rows, test " << result.test_count << " rows\n";
    if (result.CrossValidated()) {
        std::cout << std::setprecision(3) << "folds     " << result.accuracy_mean << " +/- "
                  << result.accuracy_stddev << " over " << result.folds_run << "\n";
    }

    const ic::FeatureKind used_features = spec.classifier_kind == ic::ClassifierKind::kCnn
                                              ? ic::FeatureKind::kRawPixels
                                              : spec.feature_kind;
    if (!WritePredictions(predictions, dataset, spec.fixed_test_from, used_features,
                          spec.classifier_kind, result)) {
        return 1;
    }

    if (!csv.empty()) {
        ic::BenchmarkRow row;
        row.feature_kind = spec.feature_kind;
        row.classifier_kind = spec.classifier_kind;
        row.result = result;
        std::ofstream file(csv);
        file << ic::BenchmarkToCsv({row});
        std::cout << "\nWrote " << csv << "\n";
    }
    return 0;
}

int RunScaling(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess,
               const ic::ExperimentSpec& base, const std::string& csv) {
    std::vector<int> counts;
    for (int threads = 1; threads <= ic::HardwareThreadCount(); threads *= 2) {
        counts.push_back(threads);
    }
    if (counts.empty() || counts.back() != ic::HardwareThreadCount()) {
        counts.push_back(ic::HardwareThreadCount());
    }

    const std::vector<ic::ScalingRow> scaling =
        ic::MeasureScaling(dataset, preprocess, base, counts);

    std::cout << std::left << std::setw(10) << "Threads" << std::right << std::setw(14)
              << "Total ms" << std::setw(12) << "Speedup" << std::setw(12) << "Accuracy"
              << "\n";
    std::cout << std::string(48, '-') << "\n";

    for (const ic::ScalingRow& row : scaling) {
        std::cout << std::left << std::setw(10) << row.thread_count << std::right << std::fixed
                  << std::setprecision(1) << std::setw(14) << row.total_milliseconds
                  << std::setprecision(2) << std::setw(12) << row.speedup
                  << std::setprecision(3) << std::setw(12) << row.accuracy << "\n";
    }

    if (!csv.empty()) {
        std::ofstream file(csv);
        file << ic::ScalingToCsv(scaling);
        std::cout << "\nWrote " << csv << "\n";
    }

    return 0;
}

int RunDeviceComparison(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess,
                        const ic::ExperimentSpec& base, const std::string& csv) {
    if (!ic::GpuStatus().available) {
        std::cerr << "error: no GPU is available (" << ic::GpuStatus().detail << ")\n";
        return 1;
    }

    const std::vector<ic::ClassifierKind> classifiers(std::begin(ic::kAllClassifierKinds),
                                                      std::end(ic::kAllClassifierKinds));
    const std::vector<ic::DeviceRow> rows =
        ic::MeasureDevices(dataset, preprocess, base, classifiers);

    std::cout << std::left << std::setw(18) << "Classifier" << std::right << std::setw(12)
              << "CPU ms" << std::setw(12) << "GPU ms" << std::setw(10) << "Total x"
              << std::setw(14) << "CPU predict" << std::setw(14) << "GPU predict"
              << std::setw(11) << "Predict x" << std::setw(10) << "Delta acc" << "\n";
    std::cout << std::string(101, '-') << "\n";

    for (const ic::DeviceRow& row : rows) {
        std::cout << std::left << std::setw(18) << ic::ClassifierKindName(row.classifier_kind)
                  << std::right << std::fixed << std::setprecision(0) << std::setw(12)
                  << row.cpu_milliseconds << std::setw(12) << row.gpu_milliseconds
                  << std::setprecision(2) << std::setw(10) << row.TotalSpeedup()
                  << std::setprecision(1) << std::setw(14) << row.cpu_predict_milliseconds
                  << std::setw(14) << row.gpu_predict_milliseconds << std::setprecision(2)
                  << std::setw(11) << row.speedup << std::setprecision(3) << std::setw(10)
                  << row.AccuracyDelta() << "\n";
    }

    if (!csv.empty()) {
        std::ofstream file(csv);
        file << ic::DevicesToCsv(rows);
        std::cout << "\nWrote " << csv << "\n";
    }

    return 0;
}

int RunBenchmarkTable(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess,
                      const ic::ExperimentSpec& base, const std::string& csv,
                      const std::string& predictions) {
    const std::vector<ic::BenchmarkRow> rows = ic::RunBenchmark(dataset, preprocess, base);
    for (const ic::BenchmarkRow& row : rows) {
        if (!WritePredictions(predictions, dataset, base.fixed_test_from, row.feature_kind,
                              row.classifier_kind, row.result)) {
            return 1;
        }
    }

    std::cout << std::left << std::setw(18) << "Features" << std::setw(18) << "Classifier"
              << std::right << std::setw(10) << "Accuracy" << std::setw(10) << "MacroF1"
              << std::setw(12) << "Fit ms" << std::setw(12) << "Predict ms" << std::setw(12)
              << "Model KB" << "\n";
    std::cout << std::string(92, '-') << "\n";

    for (const ic::BenchmarkRow& row : rows) {
        std::cout << std::left << std::setw(18) << ic::FeatureKindName(row.feature_kind)
                  << std::setw(18) << ic::ClassifierKindName(row.classifier_kind);

        if (!row.result.Ok()) {
            std::cout << std::right << std::setw(10) << "error  " << row.result.error << "\n";
            continue;
        }

        std::cout << std::right << std::fixed << std::setprecision(3) << std::setw(10)
                  << row.result.evaluation.accuracy << std::setw(10)
                  << row.result.evaluation.MacroF1() << std::setprecision(1) << std::setw(12)
                  << row.result.fit_milliseconds << std::setw(12)
                  << row.result.predict_milliseconds << std::setw(12)
                  << static_cast<double>(row.result.model_bytes) / 1024.0;

        if (row.result.CrossValidated()) {
            std::cout << "   " << std::setprecision(3) << row.result.accuracy_mean << " +/- "
                      << row.result.accuracy_stddev << " over " << row.result.folds_run
                      << " folds";
        }
        std::cout << "\n";
    }

    if (!csv.empty()) {
        std::ofstream file(csv);
        file << ic::BenchmarkToCsv(rows);
        std::cout << "\nWrote " << csv << "\n";
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!ParseOptions(argc, argv, options)) {
        PrintUsage();
        return 1;
    }

    ic::PreprocessSpec preprocess;
    preprocess.size = options.size;
    preprocess.grayscale = options.grayscale;
    preprocess.equalize = options.equalize;

    const ic::DatasetFormat format = ic::DetectFormat(options.dataset);
    std::cout << "Loading " << options.dataset << " (" << ic::DatasetFormatName(format)
              << ") ...\n";
    bool cache_hit = false;
    const auto load_start = std::chrono::steady_clock::now();
    const ic::DatasetLoadResult loaded =
        options.no_cache
            ? ic::LoadAnyDataset(options.dataset, preprocess, options.limit)
            : ic::LoadDatasetCached(options.dataset, preprocess, options.limit, "cache",
                                    &cache_hit);
    if (!loaded.Ok()) {
        std::cerr << "error: " << loaded.error << "\n";
        return 1;
    }

    std::cout << loaded.dataset.samples.size() << " images in " << loaded.dataset.ClassCount()
              << " classes" << (cache_hit ? " (from cache)" : "") << ", loaded in "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                           load_start)
                     .count()
              << " ms";
    if (!loaded.skipped.empty()) {
        std::cout << ", " << loaded.skipped.size() << " skipped";
    }
    std::cout << "\n"
              << preprocess.size << "x" << preprocess.size << ", " << preprocess.Channels()
              << " channel(s)\n";

    // The official test set is appended after the training images and marked off by
    // index. --limit thins the training side only: the test set is always used whole,
    // or the figure would not be the one the literature reports.
    ic::Dataset combined = loaded.dataset;
    std::size_t fixed_test_from = 0;
    if (!options.test.empty()) {
        const ic::DatasetLoadResult test =
            options.no_cache ? ic::LoadAnyDataset(options.test, preprocess, 0)
                             : ic::LoadDatasetCached(options.test, preprocess, 0, "cache");
        if (!test.Ok()) {
            std::cerr << "error: test set: " << test.error << "\n";
            return 1;
        }
        if (test.dataset.class_names != loaded.dataset.class_names) {
            std::cerr << "error: the test set's classes differ from the training set's\n";
            return 1;
        }
        fixed_test_from = combined.samples.size();
        combined.samples.insert(combined.samples.end(), test.dataset.samples.begin(),
                                test.dataset.samples.end());
        std::cout << "Test set " << options.test << ": " << test.dataset.samples.size()
                  << " images, kept apart from training\n";
    }

    ic::ExperimentSpec base;
    base.fixed_test_from = fixed_test_from;
    ApplyTrainingOverrides(options, base);
    base.seed = options.seed;
    base.fold_count = options.folds;
    base.knn.k = options.k;
    base.thread_count = options.threads > 0 ? options.threads : ic::HardwareThreadCount();
    base.augment.enabled = options.augment > 0;
    base.augment.copies = options.augment;
    base.augment.seed = options.seed;

    if (base.hog_cell_size != ic::kHogCellSize) {
        std::cout << "HOG cell " << base.hog_cell_size << "x" << base.hog_cell_size << "\n";
    }
    if (options.model_seed_set) {
        std::cout << "Model seed " << options.model_seed << "\n";
    }
    std::cout << "Using " << base.thread_count << " of " << ic::HardwareThreadCount()
              << " hardware threads\n";

    if (options.no_gpu) {
        ic::SetGpuEnabled(false);
    }
    const ic::GpuInfo& gpu = ic::GpuStatus();
    std::cout << "GPU: "
              << (gpu.available ? gpu.name + " (" + gpu.detail + ")"
                                : "not in use, " + gpu.detail)
              << (gpu.available && options.no_gpu ? ", switched off" : "") << "\n\n";

    if (!options.export_features.empty()) {
        base.feature_kind = FeatureKindFromFlag(options.features_kind);

        std::string error;
        if (!ic::ExportFeatures(options.export_features, loaded.dataset, preprocess, base,
                                &error)) {
            std::cerr << "error: " << error << "\n";
            return 1;
        }

        std::cout << "Wrote " << options.export_features << " with "
                  << ic::FeatureKindName(base.feature_kind) << " features\n";
        return 0;
    }

    if (!options.classifier.empty()) {
        if (!ClassifierKindFromFlag(options.classifier, base.classifier_kind)) {
            std::cerr << "error: unknown classifier " << options.classifier << "\n";
            return 1;
        }
        base.feature_kind = FeatureKindFromFlag(options.features_kind);
        return RunSingle(combined, preprocess, base, options.csv, options.predictions);
    }
    if (options.devices) {
        return RunDeviceComparison(combined, preprocess, base, options.csv);
    }
    if (options.scaling) {
        return RunScaling(combined, preprocess, base, options.csv);
    }
    return RunBenchmarkTable(combined, preprocess, base, options.csv, options.predictions);
}
