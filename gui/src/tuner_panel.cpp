#include "tuner_panel.h"

#include "app_shell.h"
#include "icons.h"
#include "ic/sweep.h"
#include "log.h"

#include "imgui.h"

#include <chrono>
#include <cstdio>
#include <sstream>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);

}  // namespace

TunerPanel::TunerPanel(const DatasetPanel& dataset_panel, TrainingPanel& training_panel)
    : dataset_(dataset_panel), training_(training_panel) {}

void TunerPanel::Start() {
    if (running_ || dataset_.GetDataset().Empty() || training_.Running()) {
        return;
    }

    ic::TuneSpec spec;
    spec.base = training_.CurrentSpec();
    spec.budget_seconds = static_cast<double>(budget_minutes_) * 60.0;

    const ic::Dataset dataset = dataset_.GetDataset();
    const ic::PreprocessSpec preprocess = dataset_.Spec();

    shared_ = std::make_shared<Shared>();
    std::shared_ptr<Shared> shared = shared_;
    ic::TrainingContext context;
    context.cancelled = &shared->cancel;
    context.progress = &shared->progress;

    running_ = true;
    has_result_ = false;
    Log::Instance().Info("tune", std::string(ic::ClassifierKindName(spec.base.classifier_kind)) +
                                     " for " + std::to_string(static_cast<int>(budget_minutes_)) +
                                     " min");

    pending_ = std::async(std::launch::async, [dataset, preprocess, spec, context, shared] {
        return ic::Tune(dataset, preprocess, spec, context, [shared](const ic::TuneTrial& trial) {
            std::lock_guard<std::mutex> guard(shared->mutex);
            shared->trials.push_back(trial);
        });
    });
}

void TunerPanel::TriggerStop() {
    if (running_ && shared_) {
        shared_->cancel.store(true);
    }
}

void TunerPanel::Collect() {
    if (!running_ || !pending_.valid() ||
        pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    result_ = pending_.get();
    running_ = false;
    has_result_ = true;

    if (result_.Ok()) {
        char message[160];
        std::snprintf(message, sizeof(message), "%zu trials, best %.1f%%, %+.1f points over defaults",
                      result_.trials.size(),
                      result_.trials[static_cast<std::size_t>(result_.best)].validation_accuracy *
                          100.0f,
                      result_.Gain() * 100.0f);
        Log::Instance().Ok("tune", message);
    } else {
        Log::Instance().Warn("tune", result_.error.empty() ? "stopped" : result_.error);
    }
}

void TunerPanel::Draw() {
    Collect();

    if (!ImGui::Begin(AppShell::kTuner)) {
        ImGui::End();
        return;
    }

    const ic::ExperimentSpec spec = training_.CurrentSpec();
    ImGui::TextWrapped("Random search over the parameters of %s on %s. Each trial trains on "
                       "80%% of the loaded data and is scored on the other 20%%, never on a "
                       "test set; measure the winner afterwards with Run.",
                       ic::ClassifierKindName(spec.classifier_kind),
                       ic::FeatureKindName(spec.feature_kind));

    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Time budget", &budget_minutes_, 1.0f, 60.0f, "%.0f min");
    ImGui::SameLine();

    const bool blocked = dataset_.GetDataset().Empty() || training_.Running();
    if (running_) {
        if (IconButton(Icon::kStop, "Stop")) {
            TriggerStop();
        }
    } else {
        ImGui::BeginDisabled(blocked);
        if (IconButton(Icon::kSearch, "Search")) {
            Start();
        }
        ImGui::EndDisabled();
    }

    // What the table shows: the live list while running, the finished one after.
    std::vector<ic::TuneTrial> trials;
    int best = -1;
    if (running_ && shared_) {
        {
            std::lock_guard<std::mutex> guard(shared_->mutex);
            trials = shared_->trials;
        }
        for (std::size_t i = 0; i < trials.size(); ++i) {
            if (trials[i].error.empty() &&
                (best < 0 || trials[i].validation_accuracy >
                                 trials[static_cast<std::size_t>(best)].validation_accuracy)) {
                best = static_cast<int>(i);
            }
        }
        ImGui::ProgressBar(shared_->progress.load(), ImVec2(-1.0f, 0.0f));
    } else if (has_result_) {
        trials = result_.trials;
        best = result_.best;
    }

    if (trials.empty()) {
        ImGui::TextDisabled(blocked && !running_ ? "Load a dataset and let training finish first."
                                                 : "No search run yet.");
        ImGui::End();
        return;
    }

    const float baseline = trials.front().validation_accuracy;
    if (best >= 0) {
        const ic::TuneTrial& top = trials[static_cast<std::size_t>(best)];
        char line[200];
        std::snprintf(line, sizeof(line), "Best so far: %.1f%% (%+.1f over defaults) - %s",
                      top.validation_accuracy * 100.0f, (top.validation_accuracy - baseline) * 100.0f,
                      top.description.c_str());
        IconTextColoured(Icon::kTarget, kGood, line);
        if (has_result_ && result_.validation_count > 0) {
            // The best of many trials on the same images is partly the luckiest one, so
            // a gain inside the noise of one score is no evidence for the new values.
            const float noise = ic::SweepNoisePoints(baseline, result_.validation_count);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("On %zu validation images chance alone moves a score by about %.1f points; "
                                "a smaller gain over the defaults means little.",
                                result_.validation_count, noise);
            ImGui::PopTextWrapPos();
        }

        if (!running_ && IconButton(Icon::kCheck, "Apply best parameters")) {
            training_.ApplyParameters(top.spec);
        }
        if (!running_ && has_result_ && result_.exhausted) {
            ImGui::SameLine();
            ImGui::TextDisabled("every combination in the search space was tried");
        }
    }

    if (ImGui::BeginTable("trials", 4,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                              ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY)) {
        ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 26.0f);
        ImGui::TableSetupColumn("Parameters", ImGuiTableColumnFlags_WidthStretch, 4.0f);
        ImGui::TableSetupColumn("Validation");
        ImGui::TableSetupColumn("Time");
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();

        for (std::size_t i = 0; i < trials.size(); ++i) {
            const ic::TuneTrial& t = trials[i];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Text("%d", t.index);
            ImGui::TableSetColumnIndex(1);
            if (static_cast<int>(i) == best) {
                ImGui::TextColored(kGood, "%s", t.description.c_str());
            } else {
                ImGui::TextUnformatted(t.description.c_str());
            }
            ImGui::TableSetColumnIndex(2);
            if (t.error.empty()) {
                ImGui::Text("%.1f%%", t.validation_accuracy * 100.0f);
            } else {
                ImGui::TextColored(kBad, "%s", t.error.c_str());
            }
            ImGui::TableSetColumnIndex(3);
            // A k-NN trial on a small set takes milliseconds; "0.0 s" read as nothing ran.
            if (t.seconds < 1.0) {
                ImGui::Text("%.0f ms", t.seconds * 1000.0);
            } else {
                ImGui::Text("%.1f s", t.seconds);
            }
        }
        ImGui::EndTable();
    }

    ImGui::End();
}

std::string TunerPanel::Summary() const {
    if (!has_result_ || result_.trials.empty()) {
        return {};
    }
    std::ostringstream out;
    out << "Parameter search: " << result_.trials.size()
        << " trials, scored on a 20% validation split of the loaded data.\n";
    out << "Defaults: " << result_.trials.front().description << " -> "
        << result_.trials.front().validation_accuracy * 100.0f << "%\n";
    if (result_.Ok()) {
        const ic::TuneTrial& top = result_.trials[static_cast<std::size_t>(result_.best)];
        out << "Best: " << top.description << " -> " << top.validation_accuracy * 100.0f
            << "% (" << result_.Gain() * 100.0f << " points over defaults)\n";
    }
    return out.str();
}

}  // namespace gui
