#pragma once

#include "dataset_panel.h"
#include "training_panel.h"
#include "tuner_panel.h"

#include "ic/sweep.h"

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gui {

// Checks a claim about one parameter by measuring it. The selected classifier is
// trained once per value of the chosen parameter, everything else left as set, and the
// accuracies are drawn as a curve with the current value, the best measured value and,
// when the claim came from the assistant, the value it recommended. Whether the
// advice was right is then read off the curve rather than taken on trust.
class VerifyPanel {
public:
    VerifyPanel(const DatasetPanel& dataset_panel, TrainingPanel& training_panel,
                const TunerPanel& tuner_panel);

    void Draw();
    void TriggerStop();
    bool Running() const { return running_; }

    // Sweeps the given parameter of the selected classifier with the suggested value
    // among those tried, and brings the panel to the front.
    void RequestSweep(const std::string& parameter, float suggested);

    // A plain-text account of the last sweep, for the assistant. Empty before one.
    std::string Summary() const;

private:
    struct Shared {
        std::mutex mutex;
        std::vector<ic::SweepPoint> points;
        std::atomic<bool> cancel{false};
        std::atomic<float> progress{0.0f};
    };

    void Start();
    void Collect();
    void DrawChart(const std::vector<ic::SweepPoint>& points, int best) const;
    void DrawVerdict(const std::vector<ic::SweepPoint>& points, int best) const;
    std::vector<float> ValuesToTry(const ic::SweepAxis& axis, float current) const;

    const DatasetPanel& dataset_;
    TrainingPanel& training_;
    const TunerPanel& tuner_;

    std::string parameter_;  // the axis chosen in the selector
    bool has_suggestion_ = false;
    float suggestion_ = 0.0f;
    std::string suggestion_parameter_;
    bool start_requested_ = false;

    std::shared_ptr<Shared> shared_;
    std::future<ic::SweepResult> pending_;
    bool running_ = false;

    // What the curve on screen was measured for; the selection may have moved since.
    ic::SweepResult result_;
    bool has_result_ = false;
    ic::SweepAxis axis_;
    ic::ClassifierKind classifier_ = ic::ClassifierKind::kKnn;
    ic::FeatureKind features_ = ic::FeatureKind::kRawPixels;
    float current_ = 0.0f;
    bool swept_suggestion_ = false;
    float swept_suggestion_value_ = 0.0f;
};

}  // namespace gui
