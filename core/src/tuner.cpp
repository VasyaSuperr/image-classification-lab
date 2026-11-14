// Random search.
#include "ic/tuner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>

namespace ic {
namespace {
// rates and penalties are drawn on a log scale
float LogUniform(std::mt19937& rng, float low, float high) {
    std::uniform_real_distribution<float> exponent(std::log(low), std::log(high));
    return std::exp(exponent(rng));
}

template <typename T, std::size_t N>
T Pick(std::mt19937& rng, const T (&choices)[N]) {
    std::uniform_int_distribution<std::size_t> index(0, N - 1);
    return choices[index(rng)];
}

template <typename... Args>
std::string Printf(const char* pattern, Args... args) {
    char buffer[200];
    std::snprintf(buffer, sizeof(buffer), pattern, args...);
    return buffer;
}

}

float TuneResult::Gain() const {
    if (!Ok() || trials.empty()) {
        return 0.0f;
    }
    return trials[static_cast<std::size_t>(best)].validation_accuracy -
           trials.front().validation_accuracy;
}

std::string DescribeParameters(const ExperimentSpec& spec) {
    switch (spec.classifier_kind) {
        case ClassifierKind::kKnn:
            return Printf("k=%d, %s%s", spec.knn.k, DistanceMetricName(spec.knn.metric),
                          spec.knn.distance_weighted ? ", weighted" : "");
        case ClassifierKind::kNearestCentroid:
            return DistanceMetricName(spec.centroid.metric);
        case ClassifierKind::kNaiveBayes:
            return Printf("smoothing=%.1e",
                          static_cast<double>(spec.naive_bayes.variance_smoothing));
        case ClassifierKind::kSoftmax:
            return Printf("lr=%.4f, epochs=%d, batch=%d, l2=%.1e",
                          static_cast<double>(spec.softmax.learning_rate), spec.softmax.epochs,
                          spec.softmax.batch_size, static_cast<double>(spec.softmax.l2));
        case ClassifierKind::kSvm:
            return Printf("C=%.3g, lr=%.4f, epochs=%d", static_cast<double>(spec.svm.c),
                          static_cast<double>(spec.svm.learning_rate), spec.svm.epochs);
        case ClassifierKind::kDecisionTree:
            return Printf("depth=%d, min leaf=%d, %s", spec.tree.max_depth,
                          spec.tree.min_samples_leaf, SplitCriterionName(spec.tree.criterion));
        case ClassifierKind::kRandomForest:
            return Printf("trees=%d, depth=%d, sample=%.2f", spec.forest.tree_count,
                          spec.forest.tree.max_depth,
                          static_cast<double>(spec.forest.sample_fraction));
        case ClassifierKind::kMlp: {
            std::string layers;
            for (int units : spec.mlp.hidden_layers) {
                layers += (layers.empty() ? "" : "-") + std::to_string(units);
            }
            return Printf("layers=%s, %s, lr=%.4f, epochs=%d",
                          layers.empty() ? "none" : layers.c_str(),
                          ActivationName(spec.mlp.activation),
                          static_cast<double>(spec.mlp.learning_rate), spec.mlp.epochs);
        }
        case ClassifierKind::kCnn:
            return Printf("filters=%d/%d, hidden=%d, lr=%.4f, momentum=%.2f, epochs=%d",
                          spec.cnn.filters_first, spec.cnn.filters_second, spec.cnn.hidden,
                          static_cast<double>(spec.cnn.learning_rate),
                          static_cast<double>(spec.cnn.momentum), spec.cnn.epochs);
    }
    return {};
}

ExperimentSpec DrawParameters(const ExperimentSpec& base, std::uint32_t seed,
                              std::string* description) {
    std::mt19937 rng(seed);
    ExperimentSpec spec = base;
    static const DistanceMetric kMetrics[] = {DistanceMetric::kEuclidean,
                                              DistanceMetric::kManhattan, DistanceMetric::kCosine};

    switch (spec.classifier_kind) {
        case ClassifierKind::kKnn: {
            static const int kK[] = {1, 3, 5, 7, 9, 11, 15, 21};
            static const bool kWeighted[] = {false, true};
            spec.knn.k = Pick(rng, kK);
            spec.knn.metric = Pick(rng, kMetrics);
            spec.knn.distance_weighted = Pick(rng, kWeighted);
            break;
        }
        case ClassifierKind::kNearestCentroid:
            spec.centroid.metric = Pick(rng, kMetrics);
            break;
        case ClassifierKind::kNaiveBayes:
            spec.naive_bayes.variance_smoothing = LogUniform(rng, 1e-5f, 1e-1f);
            break;
        case ClassifierKind::kSoftmax: {
            static const int kEpochs[] = {30, 60, 120};
            static const int kBatch[] = {16, 32, 64};
            spec.softmax.learning_rate = LogUniform(rng, 0.1f, 10.0f);
            spec.softmax.epochs = Pick(rng, kEpochs);
            spec.softmax.batch_size = Pick(rng, kBatch);
            spec.softmax.l2 = LogUniform(rng, 1e-6f, 1e-2f);
            break;
        }
        case ClassifierKind::kSvm: {
            static const int kEpochs[] = {100, 300, 600};
            spec.svm.c = LogUniform(rng, 0.01f, 100.0f);
            spec.svm.learning_rate = LogUniform(rng, 0.003f, 0.3f);
            spec.svm.epochs = Pick(rng, kEpochs);
            break;
        }
        case ClassifierKind::kDecisionTree: {
            static const int kDepth[] = {4, 6, 8, 12, 16, 24};
            static const int kLeaf[] = {1, 2, 5, 10};
            static const SplitCriterion kCriteria[] = {SplitCriterion::kGini,
                                                       SplitCriterion::kEntropy};
            spec.tree.max_depth = Pick(rng, kDepth);
            spec.tree.min_samples_leaf = Pick(rng, kLeaf);
            spec.tree.criterion = Pick(rng, kCriteria);
            break;
        }
        case ClassifierKind::kRandomForest: {
            static const int kTrees[] = {10, 25, 50, 100};
            static const int kDepth[] = {8, 12, 16, 24};
            static const float kSample[] = {0.5f, 0.75f, 1.0f};
            spec.forest.tree_count = Pick(rng, kTrees);
            spec.forest.tree.max_depth = Pick(rng, kDepth);
            spec.forest.sample_fraction = Pick(rng, kSample);
            break;
        }
        case ClassifierKind::kMlp: {
            static const int kFirst[] = {32, 64, 128, 256};
            static const int kSecond[] = {0, 0, 32, 64};
            static const int kEpochs[] = {30, 60, 100};
            static const Activation kActivations[] = {Activation::kRelu, Activation::kTanh};
            spec.mlp.hidden_layers = {Pick(rng, kFirst)};
            const int second = Pick(rng, kSecond);
            if (second > 0) {
                spec.mlp.hidden_layers.push_back(second);
            }
            spec.mlp.activation = Pick(rng, kActivations);
            spec.mlp.learning_rate = LogUniform(rng, 1e-3f, 0.2f);
            spec.mlp.epochs = Pick(rng, kEpochs);
            break;
        }
        case ClassifierKind::kCnn: {
            static const int kFilters[][2] = {{8, 16}, {16, 32}, {32, 64}};
            static const int kHidden[] = {0, 64, 128};
            static const float kMomentum[] = {0.0f, 0.9f};
            static const int kEpochs[] = {5, 10, 15};
            std::uniform_int_distribution<int> filters(0, 2);
            const int f = filters(rng);
            spec.cnn.filters_first = kFilters[f][0];
            spec.cnn.filters_second = kFilters[f][1];
            spec.cnn.hidden = Pick(rng, kHidden);
            spec.cnn.learning_rate = LogUniform(rng, 5e-4f, 1e-2f);
            spec.cnn.momentum = Pick(rng, kMomentum);
            spec.cnn.epochs = Pick(rng, kEpochs);
            break;
        }
    }

    if (description != nullptr) {
        *description = DescribeParameters(spec);
    }
    return spec;
}

// keeps trying until the time is up
TuneResult Tune(const Dataset& dataset, const PreprocessSpec& preprocess, const TuneSpec& spec,
                const TrainingContext& context,
                const std::function<void(const TuneTrial&)>& on_trial) {
    TuneResult result;
    if (dataset.Empty()) {
        result.error = "no dataset loaded";
        return result;
    }

    ExperimentSpec base = spec.base;
    base.fold_count = 0;
    base.fixed_test_from = 0;
    base.test_fraction = std::clamp(spec.validation_fraction, 0.05f, 0.5f);

    TrainingContext inner;
    inner.cancelled = context.cancelled;

    std::set<std::string> tried;
    const auto started = std::chrono::steady_clock::now();
    const auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };

    for (int index = 0;; ++index) {
        if (context.Cancelled()) {
            break;
        }
        if (index > 0 && (elapsed() >= spec.budget_seconds ||
                          (spec.max_trials > 0 && index >= spec.max_trials))) {
            break;
        }

        TuneTrial trial;
        trial.index = index;
        if (index == 0) {
            trial.spec = base;
            trial.description = "defaults: " + DescribeParameters(base);
            tried.insert(DescribeParameters(base));
        } else {
            bool fresh = false;
            for (std::uint32_t attempt = 0; attempt < 200 && !fresh; ++attempt) {
                trial.spec = DrawParameters(
                    base, spec.seed + static_cast<std::uint32_t>(index) * 7919u + attempt * 104729u,
                    &trial.description);
                fresh = tried.insert(trial.description).second;
            }
            if (!fresh) {
                result.exhausted = true;
                break;
            }
        }

        const double trial_started = elapsed();
        const ExperimentResult run = RunExperiment(dataset, preprocess, trial.spec, inner);
        trial.seconds = elapsed() - trial_started;
        if (context.Cancelled()) {
            break;
        }
        if (run.Ok()) {
            trial.validation_accuracy = run.evaluation.accuracy;
            result.validation_count = run.test_count;
        } else {
            trial.error = run.error;
        }

        result.trials.push_back(trial);
        if (trial.error.empty() &&
            (result.best < 0 ||
             trial.validation_accuracy >
                 result.trials[static_cast<std::size_t>(result.best)].validation_accuracy)) {
            result.best = index;
        }

        if (on_trial) {
            on_trial(result.trials.back());
        }
        context.Report(static_cast<float>(std::min(1.0, elapsed() / spec.budget_seconds)));
    }

    if (result.best < 0) {
        result.error = result.trials.empty() ? "no trial ran" : result.trials.front().error;
    }
    return result;
}

}
