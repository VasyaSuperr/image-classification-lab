// One-parameter sweeps.
#include "ic/sweep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace ic {
namespace {
const char* const kMetricNames[] = {"Euclidean", "Manhattan", "Cosine"};
constexpr DistanceMetric kMetrics[] = {DistanceMetric::kEuclidean, DistanceMetric::kManhattan,
                                       DistanceMetric::kCosine};

SweepAxis Number(const char* id, const char* label, std::vector<float> values, float minimum,
                 float maximum, bool log_scale, std::vector<const char*> aliases) {
    SweepAxis axis;
    axis.id = id;
    axis.label = label;
    axis.values = std::move(values);
    axis.minimum = minimum;
    axis.maximum = maximum;
    axis.log_scale = log_scale;
    axis.aliases = std::move(aliases);
    return axis;
}

SweepAxis Choice(const char* id, const char* label, std::vector<const char*> names) {
    SweepAxis axis;
    axis.id = id;
    axis.label = label;
    for (std::size_t i = 0; i < names.size(); ++i) {
        axis.values.push_back(static_cast<float>(i));
    }
    axis.maximum = static_cast<float>(names.size() - 1);
    axis.value_names = std::move(names);
    return axis;
}

SweepAxis MetricChoice(const char* id) {
    return Choice(id, "Distance", {kMetricNames[0], kMetricNames[1], kMetricNames[2]});
}

int MetricIndex(DistanceMetric metric) {
    for (int i = 0; i < 3; ++i) {
        if (kMetrics[i] == metric) {
            return i;
        }
    }
    return 0;
}

DistanceMetric MetricAt(float value) {
    return kMetrics[std::clamp(static_cast<int>(std::lround(value)), 0, 2)];
}

int Whole(float value) {
    return static_cast<int>(std::lround(value));
}

}

// the parameters of a classifier and their ranges
std::vector<SweepAxis> SweepAxes(ClassifierKind kind) {
    const std::vector<const char*> rate = {"learning rate", "швидкість навчання",
                                           "швидкості навчання", "крок навчання", "lr"};
    const std::vector<const char*> epochs = {"epochs", "epoch", "епох"};
    const std::vector<const char*> batch = {"batch size", "batch", "розмір пакет"};

    switch (kind) {
        case ClassifierKind::kKnn:
            return {Number("knn.k", "Neighbours (k)", {1, 3, 5, 7, 9, 11, 15, 21}, 1, 25, false,
                           {"neighbours (k)", "k =", "k=", "k to", "k до", "neighbours",
                            "neighbors", "сусідів"}),
                    MetricChoice("knn.metric")};
        case ClassifierKind::kNearestCentroid:
            return {MetricChoice("centroid.metric")};
        case ClassifierKind::kNaiveBayes:
            return {Number("nb.smoothing", "Variance smoothing",
                           {1e-5f, 1e-4f, 1e-3f, 1e-2f, 1e-1f, 1.0f}, 1e-5f, 1.0f, true,
                           {"variance smoothing", "smoothing", "згладжування"})};
        case ClassifierKind::kSoftmax:
            return {Number("softmax.lr", "Learning rate", {0.1f, 0.3f, 1.0f, 3.0f, 10.0f}, 0.05f,
                           20.0f, true, rate),
                    Number("softmax.epochs", "Epochs", {10, 30, 60, 120, 240}, 5, 500, false,
                           epochs),
                    Number("softmax.batch", "Batch size", {8, 16, 32, 64, 128}, 1, 128, false,
                           batch),
                    Number("softmax.l2", "L2", {1e-6f, 1e-5f, 1e-4f, 1e-3f, 1e-2f}, 0.0f, 0.1f,
                           true, {"l2 =", "l2=", "l2"})};
        case ClassifierKind::kSvm:
            return {Number("svm.c", "C", {0.01f, 0.1f, 1.0f, 10.0f, 100.0f}, 0.01f, 100.0f, true,
                           {"c =", "c="}),
                    Number("svm.lr", "Learning rate", {0.003f, 0.01f, 0.03f, 0.1f, 0.3f}, 0.001f,
                           2.0f, true, rate),
                    Number("svm.epochs", "Epochs", {30, 100, 300, 500}, 5, 500, false, epochs)};
        case ClassifierKind::kDecisionTree:
            return {Number("tree.depth", "Max depth", {2, 4, 6, 8, 12, 16, 24}, 1, 30, false,
                           {"max depth", "depth", "глибин"}),
                    Number("tree.leaf", "Min samples in leaf", {1, 2, 5, 10, 20}, 1, 50, false,
                           {"min samples in leaf", "samples in leaf", "min leaf", "у листку"}),
                    Choice("tree.criterion", "Criterion", {"Gini", "Entropy"})};
        case ClassifierKind::kRandomForest:
            return {Number("forest.trees", "Trees", {5, 10, 25, 50, 100}, 1, 200, false,
                           {"trees", "tree count", "number of trees", "дерев"}),
                    Number("forest.depth", "Max depth", {4, 8, 12, 16, 24}, 1, 30, false,
                           {"max depth", "depth", "глибин"}),
                    Number("forest.features", "Features per split", {4, 8, 16, 32, 64}, 0, 128,
                           false, {"features per split", "ознак на поділ"})};
        case ClassifierKind::kMlp:
            return {Number("mlp.hidden", "Hidden (L1)", {16, 32, 64, 128, 256}, 0, 256, false,
                           {"hidden (l1)", "hidden", "layers", "l1 =", "neurons", "нейронів"}),
                    Choice("mlp.activation", "Activation", {"ReLU", "tanh"}),
                    Number("mlp.lr", "Learning rate", {0.003f, 0.01f, 0.03f, 0.1f, 0.3f}, 0.001f,
                           1.0f, true, rate),
                    Number("mlp.epochs", "Epochs", {10, 30, 60, 100}, 5, 500, false, epochs),
                    Number("mlp.batch", "Batch size", {8, 16, 32, 64, 128}, 1, 128, false, batch)};
        case ClassifierKind::kCnn:
            return {Number("cnn.filters", "Filters (F1, F2 = 2 x F1)", {4, 8, 16, 32}, 1, 32,
                           false, {"filters", "f1 =", "фільтрів"}),
                    Number("cnn.kernel", "Kernel", {3, 5, 7}, 3, 7, false, {"kernel", "ядро"}),
                    Number("cnn.hidden", "Hidden", {0, 32, 64, 128, 256}, 0, 256, false,
                           {"hidden", "нейронів"}),
                    Number("cnn.lr", "Learning rate", {0.0003f, 0.001f, 0.003f, 0.01f, 0.03f},
                           0.0001f, 0.5f, true, rate),
                    Number("cnn.momentum", "Momentum", {0.0f, 0.5f, 0.9f, 0.95f}, 0.0f, 0.99f,
                           false, {"momentum", "момент"}),
                    Number("cnn.epochs", "Epochs", {2, 5, 10, 15}, 1, 100, false, epochs)};
    }
    return {};
}

bool SetParameter(ExperimentSpec& spec, const std::string& id, float value) {
    if (id == "knn.k") {
        spec.knn.k = Whole(value);
    } else if (id == "knn.metric") {
        spec.knn.metric = MetricAt(value);
    } else if (id == "centroid.metric") {
        spec.centroid.metric = MetricAt(value);
    } else if (id == "nb.smoothing") {
        spec.naive_bayes.variance_smoothing = value;
    } else if (id == "softmax.lr") {
        spec.softmax.learning_rate = value;
    } else if (id == "softmax.epochs") {
        spec.softmax.epochs = Whole(value);
    } else if (id == "softmax.batch") {
        spec.softmax.batch_size = Whole(value);
    } else if (id == "softmax.l2") {
        spec.softmax.l2 = value;
    } else if (id == "svm.c") {
        spec.svm.c = value;
    } else if (id == "svm.lr") {
        spec.svm.learning_rate = value;
    } else if (id == "svm.epochs") {
        spec.svm.epochs = Whole(value);
    } else if (id == "tree.depth") {
        spec.tree.max_depth = Whole(value);
    } else if (id == "tree.leaf") {
        spec.tree.min_samples_leaf = Whole(value);
    } else if (id == "tree.criterion") {
        spec.tree.criterion = Whole(value) == 0 ? SplitCriterion::kGini : SplitCriterion::kEntropy;
    } else if (id == "forest.trees") {
        spec.forest.tree_count = Whole(value);
    } else if (id == "forest.depth") {
        spec.forest.tree.max_depth = Whole(value);
    } else if (id == "forest.features") {
        spec.forest.tree.features_per_split = Whole(value);
    } else if (id == "mlp.hidden") {
        if (spec.mlp.hidden_layers.empty()) {
            spec.mlp.hidden_layers.push_back(Whole(value));
        } else {
            spec.mlp.hidden_layers[0] = Whole(value);
        }
    } else if (id == "mlp.activation") {
        spec.mlp.activation = Whole(value) == 0 ? Activation::kRelu : Activation::kTanh;
    } else if (id == "mlp.lr") {
        spec.mlp.learning_rate = value;
    } else if (id == "mlp.epochs") {
        spec.mlp.epochs = Whole(value);
    } else if (id == "mlp.batch") {
        spec.mlp.batch_size = Whole(value);
    } else if (id == "cnn.filters") {
        spec.cnn.filters_first = Whole(value);
        spec.cnn.filters_second = Whole(value) * 2;
    } else if (id == "cnn.kernel") {
        spec.cnn.kernel = Whole(value);
    } else if (id == "cnn.hidden") {
        spec.cnn.hidden = Whole(value);
    } else if (id == "cnn.lr") {
        spec.cnn.learning_rate = value;
    } else if (id == "cnn.momentum") {
        spec.cnn.momentum = value;
    } else if (id == "cnn.epochs") {
        spec.cnn.epochs = Whole(value);
    } else {
        return false;
    }
    return true;
}

bool GetParameter(const ExperimentSpec& spec, const std::string& id, float* value) {
    float result = 0.0f;
    if (id == "knn.k") {
        result = static_cast<float>(spec.knn.k);
    } else if (id == "knn.metric") {
        result = static_cast<float>(MetricIndex(spec.knn.metric));
    } else if (id == "centroid.metric") {
        result = static_cast<float>(MetricIndex(spec.centroid.metric));
    } else if (id == "nb.smoothing") {
        result = spec.naive_bayes.variance_smoothing;
    } else if (id == "softmax.lr") {
        result = spec.softmax.learning_rate;
    } else if (id == "softmax.epochs") {
        result = static_cast<float>(spec.softmax.epochs);
    } else if (id == "softmax.batch") {
        result = static_cast<float>(spec.softmax.batch_size);
    } else if (id == "softmax.l2") {
        result = spec.softmax.l2;
    } else if (id == "svm.c") {
        result = spec.svm.c;
    } else if (id == "svm.lr") {
        result = spec.svm.learning_rate;
    } else if (id == "svm.epochs") {
        result = static_cast<float>(spec.svm.epochs);
    } else if (id == "tree.depth") {
        result = static_cast<float>(spec.tree.max_depth);
    } else if (id == "tree.leaf") {
        result = static_cast<float>(spec.tree.min_samples_leaf);
    } else if (id == "tree.criterion") {
        result = spec.tree.criterion == SplitCriterion::kGini ? 0.0f : 1.0f;
    } else if (id == "forest.trees") {
        result = static_cast<float>(spec.forest.tree_count);
    } else if (id == "forest.depth") {
        result = static_cast<float>(spec.forest.tree.max_depth);
    } else if (id == "forest.features") {
        result = static_cast<float>(spec.forest.tree.features_per_split);
    } else if (id == "mlp.hidden") {
        result = spec.mlp.hidden_layers.empty() ? 0.0f
                                                : static_cast<float>(spec.mlp.hidden_layers[0]);
    } else if (id == "mlp.activation") {
        result = spec.mlp.activation == Activation::kRelu ? 0.0f : 1.0f;
    } else if (id == "mlp.lr") {
        result = spec.mlp.learning_rate;
    } else if (id == "mlp.epochs") {
        result = static_cast<float>(spec.mlp.epochs);
    } else if (id == "mlp.batch") {
        result = static_cast<float>(spec.mlp.batch_size);
    } else if (id == "cnn.filters") {
        result = static_cast<float>(spec.cnn.filters_first);
    } else if (id == "cnn.kernel") {
        result = static_cast<float>(spec.cnn.kernel);
    } else if (id == "cnn.hidden") {
        result = static_cast<float>(spec.cnn.hidden);
    } else if (id == "cnn.lr") {
        result = spec.cnn.learning_rate;
    } else if (id == "cnn.momentum") {
        result = spec.cnn.momentum;
    } else if (id == "cnn.epochs") {
        result = static_cast<float>(spec.cnn.epochs);
    } else {
        return false;
    }
    if (value != nullptr) {
        *value = result;
    }
    return true;
}

std::string FormatValue(const SweepAxis& axis, float value) {
    if (axis.Categorical()) {
        const int index = std::clamp(Whole(value), 0, static_cast<int>(axis.value_names.size()) - 1);
        return axis.value_names[static_cast<std::size_t>(index)];
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%g", static_cast<double>(value));
    return buffer;
}

// one standard error of the accuracy, at least half a point
float SweepNoisePoints(float accuracy, std::size_t validation_count) {
    if (validation_count == 0) {
        return kSweepMinNoisePoints;
    }
    const double p = std::clamp(static_cast<double>(accuracy), 0.0, 1.0);
    const double standard_error = std::sqrt(p * (1.0 - p) / static_cast<double>(validation_count));
    return std::max(kSweepMinNoisePoints, static_cast<float>(100.0 * standard_error));
}

SweepResult Sweep(const Dataset& dataset, const PreprocessSpec& preprocess,
                  const SweepSpec& spec, const TrainingContext& context,
                  const std::function<void(const SweepPoint&)>& on_point) {
    SweepResult result;
    result.parameter = spec.parameter;
    if (dataset.Empty()) {
        result.error = "no dataset loaded";
        return result;
    }
    if (!GetParameter(spec.base, spec.parameter, nullptr)) {
        result.error = "unknown parameter " + spec.parameter;
        return result;
    }

    std::vector<float> values = spec.values;
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    if (values.empty()) {
        result.error = "no values to try";
        return result;
    }

    ExperimentSpec base = spec.base;
    base.fold_count = 0;
    base.fixed_test_from = 0;
    base.test_fraction = std::clamp(spec.validation_fraction, 0.05f, 0.5f);

    TrainingContext inner;
    inner.cancelled = context.cancelled;

    for (std::size_t i = 0; i < values.size(); ++i) {
        if (context.Cancelled()) {
            break;
        }

        ExperimentSpec trial = base;
        SetParameter(trial, spec.parameter, values[i]);

        SweepPoint point;
        point.value = values[i];
        const auto started = std::chrono::steady_clock::now();
        const ExperimentResult run = RunExperiment(dataset, preprocess, trial, inner);
        point.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (run.Ok()) {
            point.validation_accuracy = run.evaluation.accuracy;
            result.validation_count = run.test_count;
        } else {
            point.error = run.error;
        }

        if (context.Cancelled()) {
            break;
        }

        result.points.push_back(point);
        const int index = static_cast<int>(result.points.size()) - 1;
        if (point.error.empty() &&
            (result.best < 0 ||
             point.validation_accuracy >
                 result.points[static_cast<std::size_t>(result.best)].validation_accuracy)) {
            result.best = index;
        }

        if (on_point) {
            on_point(point);
        }
        context.Report(static_cast<float>(i + 1) / static_cast<float>(values.size()));
    }

    if (result.best < 0) {
        result.error = result.points.empty() ? "no value was measured" : result.points.front().error;
    }
    return result;
}

}
