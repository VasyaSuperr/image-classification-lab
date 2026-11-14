#include "verify_panel.h"

#include "app_shell.h"
#include "help.h"
#include "icons.h"
#include "log.h"

#include "imgui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImVec4 kAccent(0.55f, 0.75f, 1.0f, 1.0f);

bool Same(float a, float b) {
    return std::abs(a - b) <= 1e-6f * std::max(1.0f, std::abs(a));
}

const ic::SweepPoint* PointAt(const std::vector<ic::SweepPoint>& points, float value) {
    for (const ic::SweepPoint& point : points) {
        if (Same(point.value, value) && point.error.empty()) {
            return &point;
        }
    }
    return nullptr;
}

const ic::Text kAbout = {
    "Trains the selected classifier once per value of one parameter, with everything else "
    "as set, and scores each on a validation part (20%) of the loaded data. Use it to "
    "check advice such as \"raise k to 7\": the curve shows whether that value is really "
    "better than the current one.",
    "Навчає обраний класифікатор по разу для кожного значення одного параметра, не "
    "змінюючи решту, і оцінює кожен на валідаційній частині (20%) завантажених даних. "
    "Так перевіряється порада на кшталт «збільшіть k до 7»: крива показує, чи справді це "
    "значення краще за поточне."};

}  // namespace

VerifyPanel::VerifyPanel(const DatasetPanel& dataset_panel, TrainingPanel& training_panel,
                         const TunerPanel& tuner_panel)
    : dataset_(dataset_panel), training_(training_panel), tuner_(tuner_panel) {}

void VerifyPanel::RequestSweep(const std::string& parameter, float suggested) {
    parameter_ = parameter;
    suggestion_parameter_ = parameter;
    suggestion_ = suggested;
    has_suggestion_ = true;
    start_requested_ = true;
    ImGui::SetWindowFocus(AppShell::kVerify);
}

void VerifyPanel::TriggerStop() {
    if (running_ && shared_) {
        shared_->cancel.store(true);
    }
}

std::vector<float> VerifyPanel::ValuesToTry(const ic::SweepAxis& axis, float current) const {
    std::vector<float> values = axis.values;
    if (axis.Categorical()) {
        return values;
    }
    // The current value is always on the curve: it is what any other value is judged
    // against. The suggested one joins it for the same reason.
    const auto add = [&](float value) {
        const bool listed = std::any_of(values.begin(), values.end(),
                                        [&](float v) { return Same(v, value); });
        if (!listed && value >= axis.minimum && value <= axis.maximum) {
            values.push_back(value);
        }
    };
    add(current);
    if (has_suggestion_ && suggestion_parameter_ == axis.id) {
        add(suggestion_);
    }
    std::sort(values.begin(), values.end());
    return values;
}

void VerifyPanel::Start() {
    if (running_ || dataset_.GetDataset().Empty() || training_.Running() || tuner_.Running()) {
        return;
    }

    ic::SweepSpec spec;
    spec.base = training_.CurrentSpec();
    spec.parameter = parameter_;

    const std::vector<ic::SweepAxis> axes = ic::SweepAxes(spec.base.classifier_kind);
    const auto axis = std::find_if(axes.begin(), axes.end(), [&](const ic::SweepAxis& candidate) {
        return parameter_ == candidate.id;
    });
    if (axis == axes.end() || !ic::GetParameter(spec.base, parameter_, &current_)) {
        return;
    }
    spec.values = ValuesToTry(*axis, current_);

    axis_ = *axis;
    classifier_ = spec.base.classifier_kind;
    features_ = spec.base.feature_kind;
    swept_suggestion_ = has_suggestion_ && suggestion_parameter_ == parameter_;
    swept_suggestion_value_ = suggestion_;

    const ic::Dataset dataset = dataset_.GetDataset();
    const ic::PreprocessSpec preprocess = dataset_.Spec();

    shared_ = std::make_shared<Shared>();
    std::shared_ptr<Shared> shared = shared_;
    ic::TrainingContext context;
    context.cancelled = &shared->cancel;
    context.progress = &shared->progress;

    running_ = true;
    has_result_ = false;
    Log::Instance().Info("verify", std::string(ic::ClassifierKindName(classifier_)) + ", " +
                                       axis_.label + " over " +
                                       std::to_string(spec.values.size()) + " values");

    pending_ = std::async(std::launch::async, [dataset, preprocess, spec, context, shared] {
        return ic::Sweep(dataset, preprocess, spec, context, [shared](const ic::SweepPoint& point) {
            std::lock_guard<std::mutex> guard(shared->mutex);
            shared->points.push_back(point);
        });
    });
}

void VerifyPanel::Collect() {
    if (!running_ || !pending_.valid() ||
        pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    result_ = pending_.get();
    running_ = false;
    has_result_ = true;

    if (result_.Ok()) {
        const ic::SweepPoint& top = result_.points[static_cast<std::size_t>(result_.best)];
        char message[160];
        std::snprintf(message, sizeof(message), "%s: best %s = %s, %.1f%% on validation",
                      ic::ClassifierKindName(classifier_), axis_.label,
                      ic::FormatValue(axis_, top.value).c_str(), top.validation_accuracy * 100.0f);
        Log::Instance().Ok("verify", message);
    } else {
        Log::Instance().Warn("verify", result_.error.empty() ? "stopped" : result_.error);
    }
}

void VerifyPanel::DrawVerdict(const std::vector<ic::SweepPoint>& points, int best) const {
    if (best < 0) {
        return;
    }
    const ic::SweepPoint& top = points[static_cast<std::size_t>(best)];
    const ic::SweepPoint* current = PointAt(points, current_);
    char line[260];
    // A difference smaller than what chance alone does to a score on this many images
    // is reported as no difference rather than as a win (see ic::SweepNoisePoints).
    const std::size_t images = has_result_ ? result_.validation_count : 0;
    const float noise = ic::SweepNoisePoints(
        current != nullptr ? current->validation_accuracy : top.validation_accuracy, images);

    if (swept_suggestion_ && !running_) {
        const ic::SweepPoint* suggested = PointAt(points, swept_suggestion_value_);
        const std::string value = ic::FormatValue(axis_, swept_suggestion_value_);
        if (suggested == nullptr || current == nullptr) {
            ImGui::TextDisabled("The suggested value was not measured.");
        } else if (Same(suggested->value, current->value)) {
            ImGui::TextDisabled("The suggested value %s is the one already set.", value.c_str());
        } else {
            const float gain =
                (suggested->validation_accuracy - current->validation_accuracy) * 100.0f;
            const char* pattern =
                "%s: %s = %s gives %.1f%% against %.1f%% at the current %s (%+.1f points).";
            const char* verdict = "No measurable difference";
            ImVec4 colour = kWarn;
            Icon icon = Icon::kInfo;
            if (gain > noise) {
                verdict = "Advice confirmed";
                colour = kGood;
                icon = Icon::kCheckCircle;
            } else if (gain < -noise) {
                verdict = "Advice not confirmed";
                colour = kBad;
                icon = Icon::kXCircle;
            }
            std::snprintf(line, sizeof(line), pattern, verdict, axis_.label, value.c_str(),
                          suggested->validation_accuracy * 100.0f,
                          current->validation_accuracy * 100.0f,
                          ic::FormatValue(axis_, current_).c_str(), gain);
            // Drawn in two parts so that the sentence wraps in a narrow panel.
            DrawIcon(icon, ImGui::GetColorU32(colour));
            ImGui::SameLine();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(colour, "%s", line);
            ImGui::PopTextWrapPos();
        }
    }

    if (current != nullptr) {
        std::snprintf(line, sizeof(line), "Best measured: %s = %s, %.1f%% (current %s: %.1f%%)",
                      axis_.label, ic::FormatValue(axis_, top.value).c_str(),
                      top.validation_accuracy * 100.0f, ic::FormatValue(axis_, current_).c_str(),
                      current->validation_accuracy * 100.0f);
    } else {
        std::snprintf(line, sizeof(line), "Best measured: %s = %s, %.1f%%", axis_.label,
                      ic::FormatValue(axis_, top.value).c_str(),
                      top.validation_accuracy * 100.0f);
    }
    IconTextColoured(Icon::kTarget, kGood, line);
    if (images > 0) {
        const bool within = current != nullptr &&
                            (top.validation_accuracy - current->validation_accuracy) * 100.0f <= noise;
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("On %zu validation images chance alone moves a score by about %.1f points%s",
                            images, noise,
                            within && !Same(top.value, current->value)
                                ? ": the best is not clearly better than the current value."
                                : ".");
        ImGui::PopTextWrapPos();
    }
}

void VerifyPanel::DrawChart(const std::vector<ic::SweepPoint>& points, int best) const {
    const float height = 170.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = std::max(120.0f, ImGui::GetContentRegionAvail().x);
    ImGui::Dummy(ImVec2(width, height));

    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + height),
                        ImGui::GetColorU32(ImGuiCol_FrameBg), 4.0f);

    float low = 1.0f;
    float high = 0.0f;
    for (const ic::SweepPoint& point : points) {
        if (point.error.empty()) {
            low = std::min(low, point.validation_accuracy);
            high = std::max(high, point.validation_accuracy);
        }
    }
    if (high < low) {
        return;
    }
    // A flat curve must look flat: without a floor on the range, a spread of a tenth
    // of a point would be stretched over the whole height and read as a big effect.
    const float span = std::max(high - low, 0.02f);
    const float middle = (high + low) * 0.5f;
    low = middle - span * 0.5f;
    high = middle + span * 0.5f;

    const float line_height = ImGui::GetTextLineHeight();
    const float top = origin.y + line_height + 12.0f;
    const float bottom = origin.y + height - line_height - 10.0f;
    // The values are spaced evenly rather than to scale: grids here are logarithmic
    // or uneven by design, and to scale the low end would collapse into one point.
    const float slot = width / static_cast<float>(points.size());
    const auto place = [&](std::size_t index, float accuracy) {
        return ImVec2(origin.x + (static_cast<float>(index) + 0.5f) * slot,
                      bottom - (accuracy - low) / (high - low) * (bottom - top));
    };

    const ImU32 line_colour = ImGui::GetColorU32(ImGuiCol_PlotLines);
    const ImU32 text_colour = ImGui::GetColorU32(ImGuiCol_Text);
    const ImU32 dim_colour = ImGui::GetColorU32(ImGuiCol_TextDisabled);

    bool have_previous = false;
    ImVec2 previous;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const ic::SweepPoint& point = points[i];

        const std::string label = ic::FormatValue(axis_, point.value);
        const float label_width = ImGui::CalcTextSize(label.c_str()).x;
        draw->AddText(ImVec2(origin.x + (static_cast<float>(i) + 0.5f) * slot - label_width * 0.5f,
                             origin.y + height - line_height - 4.0f),
                      dim_colour, label.c_str());

        if (!point.error.empty()) {
            have_previous = false;
            continue;
        }
        const ImVec2 at = place(i, point.validation_accuracy);
        if (have_previous) {
            draw->AddLine(previous, at, line_colour, 2.0f);
        }
        previous = at;
        have_previous = true;
    }

    for (std::size_t i = 0; i < points.size(); ++i) {
        const ic::SweepPoint& point = points[i];
        if (!point.error.empty()) {
            continue;
        }
        const ImVec2 at = place(i, point.validation_accuracy);
        const bool is_best = static_cast<int>(i) == best;
        draw->AddCircleFilled(at, 4.0f, is_best ? ImGui::GetColorU32(kGood) : line_colour);
        if (Same(point.value, current_)) {
            draw->AddCircle(at, 8.0f, ImGui::GetColorU32(kAccent), 0, 2.0f);
        }
        if (swept_suggestion_ && Same(point.value, swept_suggestion_value_)) {
            draw->AddCircle(at, 11.0f, ImGui::GetColorU32(kWarn), 0, 2.0f);
        }

        char value[16];
        std::snprintf(value, sizeof(value), "%.1f", point.validation_accuracy * 100.0f);
        const float value_width = ImGui::CalcTextSize(value).x;
        draw->AddText(ImVec2(at.x - value_width * 0.5f, at.y - line_height - 12.0f), text_colour,
                      value);
    }

    ImGui::TextColored(kGood, "best");
    ImGui::SameLine();
    ImGui::TextColored(kAccent, "(o) current");
    if (swept_suggestion_) {
        ImGui::SameLine();
        ImGui::TextColored(kWarn, "(O) suggested by the assistant");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("- validation accuracy, %%, by %s", axis_.label);
}

void VerifyPanel::Draw() {
    Collect();

    if (!ImGui::Begin(AppShell::kVerify)) {
        ImGui::End();
        return;
    }

    const ic::ExperimentSpec spec = training_.CurrentSpec();
    const std::vector<ic::SweepAxis> axes = ic::SweepAxes(spec.classifier_kind);
    auto axis = std::find_if(axes.begin(), axes.end(), [&](const ic::SweepAxis& candidate) {
        return parameter_ == candidate.id;
    });
    if (axis == axes.end()) {
        // The classifier changed under the panel: start from its first parameter.
        axis = axes.begin();
        parameter_ = axis->id;
        start_requested_ = false;
    }

    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", kAbout.Get(HelpLanguage()));
    ImGui::PopTextWrapPos();

    ImGui::Text("%s on %s", ic::ClassifierKindName(spec.classifier_kind),
                ic::FeatureKindName(spec.feature_kind));

    ImGui::SetNextItemWidth(220.0f);
    ImGui::BeginDisabled(running_);
    if (ImGui::BeginCombo("Parameter", axis->label)) {
        for (const ic::SweepAxis& candidate : axes) {
            if (ImGui::Selectable(candidate.label, parameter_ == candidate.id)) {
                parameter_ = candidate.id;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    HelpMarker(axis->id);

    float current = 0.0f;
    ic::GetParameter(spec, axis->id, &current);
    const bool suggestion_applies = has_suggestion_ && suggestion_parameter_ == axis->id;

    std::string values;
    for (float value : ValuesToTry(*axis, current)) {
        values += (values.empty() ? "" : ", ") + ic::FormatValue(*axis, value);
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Values: %s. Now set: %s.", values.c_str(),
                        ic::FormatValue(*axis, current).c_str());
    ImGui::PopTextWrapPos();

    if (suggestion_applies) {
        ImGui::TextColored(kWarn, "Assistant suggested %s = %s", axis->label,
                           ic::FormatValue(*axis, suggestion_).c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Forget")) {
            has_suggestion_ = false;
        }
    }

    const bool blocked =
        dataset_.GetDataset().Empty() || training_.Running() || tuner_.Running();
    if (running_) {
        if (IconButton(Icon::kStop, "Stop")) {
            TriggerStop();
        }
    } else {
        ImGui::BeginDisabled(blocked);
        if (IconButton(Icon::kCheckCircle, "Measure") || (start_requested_ && !blocked)) {
            start_requested_ = false;
            Start();
        }
        ImGui::EndDisabled();
    }

    std::vector<ic::SweepPoint> points;
    int best = -1;
    if (running_ && shared_) {
        {
            std::lock_guard<std::mutex> guard(shared_->mutex);
            points = shared_->points;
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (points[i].error.empty() &&
                (best < 0 || points[i].validation_accuracy >
                                 points[static_cast<std::size_t>(best)].validation_accuracy)) {
                best = static_cast<int>(i);
            }
        }
        ImGui::SameLine();
        ImGui::ProgressBar(shared_->progress.load(), ImVec2(-1.0f, 0.0f));
    } else if (has_result_) {
        points = result_.points;
        best = result_.best;
    }

    if (points.empty()) {
        ImGui::TextDisabled(blocked && !running_ ? "Load a dataset and let training finish first."
                                                 : "Nothing measured yet.");
        ImGui::End();
        return;
    }

    ImGui::Separator();
    ImGui::TextDisabled("Measured for %s on %s", ic::ClassifierKindName(classifier_),
                        ic::FeatureKindName(features_));
    DrawVerdict(points, best);
    DrawChart(points, best);

    // Only while the curve still describes what is selected: applying a depth measured
    // for a tree to a forest picked since would set a value nobody measured.
    const bool still_selected = spec.classifier_kind == classifier_ && !running_ && best >= 0;
    ImGui::BeginDisabled(!still_selected);
    if (IconButton(Icon::kCheck, "Apply best value")) {
        ic::ExperimentSpec tuned = spec;
        ic::SetParameter(tuned, axis_.id, points[static_cast<std::size_t>(best)].value);
        training_.ApplyParameters(tuned);
    }
    ImGui::EndDisabled();

    if (ImGui::BeginTable("sweep", 3,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                              ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn(axis_.label);
        ImGui::TableSetupColumn("Validation");
        ImGui::TableSetupColumn("Time");
        ImGui::TableHeadersRow();
        for (std::size_t i = 0; i < points.size(); ++i) {
            const ic::SweepPoint& point = points[i];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const std::string value = ic::FormatValue(axis_, point.value);
            if (static_cast<int>(i) == best) {
                ImGui::TextColored(kGood, "%s", value.c_str());
            } else {
                ImGui::TextUnformatted(value.c_str());
            }
            ImGui::TableSetColumnIndex(1);
            if (point.error.empty()) {
                ImGui::Text("%.1f%%", point.validation_accuracy * 100.0f);
            } else {
                ImGui::TextColored(kBad, "%s", point.error.c_str());
            }
            ImGui::TableSetColumnIndex(2);
            if (point.seconds < 1.0) {
                ImGui::Text("%.0f ms", point.seconds * 1000.0);
            } else {
                ImGui::Text("%.1f s", point.seconds);
            }
        }
        ImGui::EndTable();
    }

    ImGui::End();
}

std::string VerifyPanel::Summary() const {
    if (!has_result_ || result_.points.empty()) {
        return {};
    }
    std::ostringstream out;
    out << "PARAMETER SWEEP (scored on a 20% validation split of the loaded data): "
        << ic::ClassifierKindName(classifier_) << " on " << ic::FeatureKindName(features_)
        << ", " << axis_.label << ":";
    char value[48];
    for (const ic::SweepPoint& point : result_.points) {
        if (point.error.empty()) {
            std::snprintf(value, sizeof(value), " %s -> %.1f%%;",
                          ic::FormatValue(axis_, point.value).c_str(),
                          point.validation_accuracy * 100.0f);
            out << value;
        }
    }
    if (result_.Ok()) {
        const ic::SweepPoint& top = result_.points[static_cast<std::size_t>(result_.best)];
        std::snprintf(value, sizeof(value), " %.1f%%", top.validation_accuracy * 100.0f);
        out << " BEST VALUE: " << ic::FormatValue(axis_, top.value) << "," << value << ".";
    }
    out << " Value set when measured: " << ic::FormatValue(axis_, current_) << ".\n";
    return out.str();
}

}  // namespace gui
