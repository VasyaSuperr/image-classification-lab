#include "network_comparison.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>

namespace gui {

namespace {

// The first kPerClass images of every class, in their dataset order.
ic::Dataset Sample(const ic::Dataset& dataset, std::size_t per_class) {
    ic::Dataset sample;
    sample.class_names = dataset.class_names;
    std::map<int, std::size_t> taken;
    for (const ic::Sample& item : dataset.samples) {
        if (taken[item.label]++ < per_class) {
            sample.samples.push_back(item);
        }
    }
    return sample;
}

}  // namespace

NetworkComparison::~NetworkComparison() {
    Cancel();
}

void NetworkComparison::Cancel() {
    if (pending_.valid()) {
        cancel_.store(true);
        pending_.wait();
        pending_ = {};
    }
}

bool NetworkComparison::SameData(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess) const {
    return dataset_ == static_cast<const void*>(dataset.samples.data()) && dataset_size_ == dataset.samples.size() &&
           preprocess_.size == preprocess.size && preprocess_.grayscale == preprocess.grayscale &&
           preprocess_.equalize == preprocess.equalize;
}

void NetworkComparison::Forget(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess) {
    if (dataset_ == nullptr || SameData(dataset, preprocess)) {
        return;
    }
    Cancel();
    mlp_ = {};
    cnn_ = {};
    error_.clear();
    dataset_ = nullptr;
}

void NetworkComparison::Start(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess, int threads) {
    Cancel();
    mlp_ = {};
    cnn_ = {};
    error_.clear();
    cancel_.store(false);
    progress_.store(0.0f);
    dataset_ = dataset.samples.data();
    dataset_size_ = dataset.samples.size();
    preprocess_ = preprocess;

    auto sample = std::make_shared<ic::Dataset>(Sample(dataset, kPerClass));
    images_ = sample->samples.size();
    Log::Instance().Info("compare", "training an MLP and a CNN on " + std::to_string(images_) + " images");

    pending_ = std::async(std::launch::async, [this, sample, preprocess, threads] {
        // Default settings for both, one holdout split: the same 80% to learn from and
        // the same 20% to score on, so their accuracies can be set side by side.
        ic::ExperimentSpec spec;
        spec.feature_kind = ic::FeatureKind::kRawPixels;
        spec.fold_count = 0;
        spec.test_fraction = 0.2f;
        spec.thread_count = std::max(1, threads);

        ic::TrainingContext context;
        context.cancelled = &cancel_;
        context.progress = &progress_;

        Trained trained;
        // The MLP takes seconds, the CNN most of the time: the bar is split to match.
        spec.classifier_kind = ic::ClassifierKind::kMlp;
        context.progress_from = 0.0f;
        context.progress_span = 0.1f;
        trained.mlp = ic::RunExperiment(*sample, preprocess, spec, context);
        if (!cancel_.load()) {
            spec.classifier_kind = ic::ClassifierKind::kCnn;
            context.progress_from = 0.1f;
            context.progress_span = 0.9f;
            trained.cnn = ic::RunExperiment(*sample, preprocess, spec, context);
        }
        return trained;
    });
}

void NetworkComparison::Poll() {
    if (!pending_.valid() || pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    Trained trained = pending_.get();
    pending_ = {};
    if (cancel_.load()) {
        return;
    }
    if (!trained.mlp.Ok() || !trained.mlp.model) {
        error_ = "MLP: " + (trained.mlp.error.empty() ? std::string("no model") : trained.mlp.error);
    } else if (!trained.cnn.Ok() || !trained.cnn.model) {
        error_ = "CNN: " + (trained.cnn.error.empty() ? std::string("no model") : trained.cnn.error);
    }
    if (!error_.empty()) {
        Log::Instance().Error("compare", error_);
        return;
    }
    mlp_ = std::move(trained.mlp);
    cnn_ = std::move(trained.cnn);
    char line[160];
    std::snprintf(line, sizeof(line), "MLP %.1f%%, CNN %.1f%% on the same held-out images",
                  mlp_.evaluation.accuracy * 100.0f, cnn_.evaluation.accuracy * 100.0f);
    Log::Instance().Ok("compare", line);
}

}  // namespace gui
