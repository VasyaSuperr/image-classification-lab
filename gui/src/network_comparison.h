#pragma once

#include "ic/dataset.h"
#include "ic/experiment.h"
#include "ic/preprocess.h"

#include <atomic>
#include <cstddef>
#include <future>
#include <memory>

namespace gui {

// An MLP and a CNN trained side by side on the same images of the open dataset, with
// the program's default settings, so that the two kinds of network can be compared on
// one picture. The active model may be either, or neither, and cannot stand in for the
// other: a fair comparison needs both trained on the same data.
//
// Training runs in the background and only when asked for, since the CNN takes from
// half a minute to a few minutes.
class NetworkComparison {
public:
    // Images taken per class: enough for both to learn, few enough to finish quickly.
    static constexpr std::size_t kPerClass = 200;

    NetworkComparison() = default;
    ~NetworkComparison();
    NetworkComparison(const NetworkComparison&) = delete;
    NetworkComparison& operator=(const NetworkComparison&) = delete;

    void Start(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess, int threads);
    // Collects a finished training; call once per frame.
    void Poll();
    // Drops both networks when they were trained on another dataset or preparation.
    void Forget(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess);

    bool Running() const { return pending_.valid(); }
    bool Ready() const { return mlp_.model != nullptr && cnn_.model != nullptr; }
    float Progress() const { return progress_.load(); }
    const std::string& Error() const { return error_; }
    std::size_t Images() const { return images_; }

    const ic::ExperimentResult& Mlp() const { return mlp_; }
    const ic::ExperimentResult& Cnn() const { return cnn_; }
    const ic::PreprocessSpec& Preprocess() const { return preprocess_; }

private:
    struct Trained {
        ic::ExperimentResult mlp;
        ic::ExperimentResult cnn;
    };

    void Cancel();
    bool SameData(const ic::Dataset& dataset, const ic::PreprocessSpec& preprocess) const;

    std::atomic<bool> cancel_{false};
    std::atomic<float> progress_{0.0f};
    std::future<Trained> pending_;
    ic::ExperimentResult mlp_;
    ic::ExperimentResult cnn_;
    std::string error_;
    std::size_t images_ = 0;

    // What the networks were trained on, to notice when that changes.
    const void* dataset_ = nullptr;
    std::size_t dataset_size_ = 0;
    ic::PreprocessSpec preprocess_;
};

}  // namespace gui
