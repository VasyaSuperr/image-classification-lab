#pragma once

#include "active_model.h"
#include "app_shell.h"
#include "dataset_panel.h"

#include "ic/experiment.h"

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gui {

// Shared with the worker thread: the panel reads it every frame to draw the live
// training curve while the classifier writes to it from its epoch callback.
struct LiveTrainingState {
    std::mutex mutex;
    std::vector<float> loss;
    std::vector<float> accuracy;
    std::atomic<bool> cancel{false};
    std::atomic<int> epoch{0};
    std::atomic<int> total_epochs{0};
    std::atomic<float> progress{0.0f};
    // Which fit of a cross-validated run the curves belong to; fold_count is fixed
    // before the worker starts and 0 for a holdout run.
    std::atomic<int> fold{0};
    int fold_count = 0;
};

class TrainingPanel {
public:
    TrainingPanel(const DatasetPanel& dataset_panel, ActiveModel& active_model);

    void Draw();
    void DrawBenchmarkPanel();

    // Driven by the toolbar and the menu bar.
    void TriggerRun() { RunSingle(); }
    void TriggerBenchmark() { RunBenchmark(); }
    void TriggerStop();
    void TriggerExport() { export_requested_ = true; }

    bool Running() const { return running_; }
    bool HasResult() const { return has_result_ && result_.Ok(); }

    const ic::ExperimentResult& LastResult() const { return result_; }
    const std::string& LastCaption() const { return result_caption_; }
    const ic::ExperimentSpec& Spec() const { return spec_; }
    const std::vector<ic::BenchmarkRow>& BenchmarkRows() const { return benchmark_; }

    // Sets the representation and classifier the next run uses, as if picked in the
    // selectors. The advisor applies its recommendation through this.
    void Select(ic::FeatureKind features, ic::ClassifierKind classifier);

    // The spec a Run would use now, and the way back: takes the parameters of the
    // classifier a search tuned, leaving everything else as the user set it.
    ic::ExperimentSpec CurrentSpec() const { return BuildSpec(); }
    void ApplyParameters(const ic::ExperimentSpec& tuned);

    std::vector<StatusItem> StatusItems(const DatasetPanel& dataset) const;
    std::string StatusTrailing() const;

private:
    void DrawSelectors();
    void DrawParameters();
    void DrawKnnParameters();
    void DrawCentroidParameters();
    void DrawNaiveBayesParameters();
    void DrawSoftmaxParameters();
    void DrawMlpParameters();
    void DrawSvmParameters();
    void DrawTreeParameters();
    void DrawForestParameters();
    void DrawCnnParameters();
    void DrawProgress();
    void DrawHeadline();
    void DrawRunHistory();

    void RunSingle();
    void RunBenchmark();
    void CollectFinished();
    void OnParameterChanged();
    bool CurrentClassifierIsIterative() const;
    ic::ExperimentSpec BuildSpec() const;
    void ExportCsv();

    const DatasetPanel& dataset_;
    ActiveModel& active_;

    ic::ExperimentSpec spec_;
    bool use_cross_validation_ = true;
    int fold_count_ = 5;
    bool live_update_ = true;

    int hidden_first_ = 64;
    int hidden_second_ = 0;

    std::future<ic::ExperimentResult> pending_single_;
    std::future<std::vector<ic::BenchmarkRow>> pending_benchmark_;
    std::shared_ptr<LiveTrainingState> live_;
    bool running_ = false;
    bool benchmarking_ = false;  // the run in progress is the whole benchmark
    bool benchmark_stopped_ = false;  // the last benchmark was stopped by the user
    bool rerun_queued_ = false;
    bool export_requested_ = false;

    ic::ExperimentResult result_;
    bool has_result_ = false;
    std::string result_caption_;
    double last_wall_ms_ = 0.0;

    std::vector<ic::BenchmarkRow> benchmark_;

    struct HistoryEntry {
        int index = 0;
        std::string features;
        std::string classifier;
        std::string settings;  // the parameters that matter for this classifier, short
        float accuracy = 0.0f;
        double wall_ms = 0.0;
    };
    std::vector<HistoryEntry> history_;
    int run_counter_ = 0;
};

}  // namespace gui
