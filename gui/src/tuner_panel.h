#pragma once

#include "dataset_panel.h"
#include "training_panel.h"

#include "ic/tuner.h"

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

namespace gui {

// Runs a random search over the selected classifier's parameters for a time budget
// the user sets, shows every trial as it finishes, and hands the best parameters back
// to the training panel. It scores on a validation part of the loaded data only.
class TunerPanel {
public:
    TunerPanel(const DatasetPanel& dataset_panel, TrainingPanel& training_panel);

    void Draw();
    void TriggerStop();
    bool Running() const { return running_; }

    // A plain-text account of the last search, for the assistant. Empty before one.
    std::string Summary() const;

private:
    struct Shared {
        std::mutex mutex;
        std::vector<ic::TuneTrial> trials;
        std::atomic<bool> cancel{false};
        std::atomic<float> progress{0.0f};
    };

    void Start();
    void Collect();

    const DatasetPanel& dataset_;
    TrainingPanel& training_;

    float budget_minutes_ = 5.0f;
    std::shared_ptr<Shared> shared_;
    std::future<ic::TuneResult> pending_;
    bool running_ = false;
    ic::TuneResult result_;
    bool has_result_ = false;
};

}  // namespace gui
