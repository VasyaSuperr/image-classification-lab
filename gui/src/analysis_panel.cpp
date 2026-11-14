#include "analysis_panel.h"

#include "app_shell.h"
#include "icons.h"

#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cstdio>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);

const char* NameOf(const std::vector<std::string>& names, int index) {
    return index >= 0 && static_cast<std::size_t>(index) < names.size()
               ? names[static_cast<std::size_t>(index)].c_str()
               : "?";
}

}  // namespace

void AnalysisPanel::RebuildMistakeTextures() {
    mistake_textures_.clear();
    mistake_indices_.clear();

    const ic::ExperimentResult& result = training_.LastResult();
    const ic::Dataset& dataset = dataset_.GetDataset();

    const std::size_t shown =
        std::min<std::size_t>(result.mistakes.size(), static_cast<std::size_t>(max_shown_));

    for (std::size_t i = 0; i < shown; ++i) {
        const ic::Misclassification& mistake = result.mistakes[i];
        if (mistake.sample_index >= dataset.samples.size()) {
            continue;
        }

        auto texture = std::make_unique<Texture>();
        texture->Upload(dataset.samples[mistake.sample_index].image);
        mistake_textures_.push_back(std::move(texture));
        mistake_indices_.push_back(i);
    }

    mistakes_built_for_ = result.model.get();
    mistakes_shown_for_ = max_shown_;
}

void AnalysisPanel::RebuildWeightTextures() {
    weight_textures_.clear();

    const ic::ExperimentResult& result = training_.LastResult();
    weights_built_for_ = result.model.get();

    if (!result.model || !ic::HasClassWeights(*result.model)) {
        return;
    }

    const ic::PreprocessSpec& spec = dataset_.Spec();
    const std::size_t count = std::max<std::size_t>(dataset_.GetDataset().ClassCount(), 1);

    // Over raw pixels the map shows weight times pixel spread; bare weights were
    // dominated by the always-black border of MNIST, where standardisation had left
    // large weights that never affect a prediction.
    std::vector<float> spread;
    if (training_.Spec().feature_kind == ic::FeatureKind::kRawPixels) {
        spread = ic::PixelSpread(dataset_.GetDataset());
    }

    for (std::size_t i = 0; i < count; ++i) {
        std::vector<float> weights = ic::ClassWeights(*result.model, i);
        if (spread.size() == weights.size()) {
            for (std::size_t j = 0; j < weights.size(); ++j) {
                weights[j] *= spread[j];
            }
        }
        auto texture = std::make_unique<Texture>();

        const ic::Image heatmap = ic::WeightsToHeatmap(weights, spec.size, spec.Channels());
        if (!heatmap.Empty()) {
            texture->Upload(heatmap);
        }
        weight_textures_.push_back(std::move(texture));
    }
}

void AnalysisPanel::Draw() {
    if (!ImGui::Begin(AppShell::kAnalysis)) {
        ImGui::End();
        return;
    }

    const ic::ExperimentResult& result = training_.LastResult();
    if (!result.Ok() || !result.model) {
        ImGui::TextDisabled("Run an experiment to analyse it.");
        ImGui::End();
        return;
    }

    if (ImGui::BeginTabBar("analysis_tabs")) {
        if (BeginIconTabItem(Icon::kGrid, "Per class")) {
            DrawPerClass();
            ImGui::EndTabItem();
        }
        if (BeginIconTabItem(Icon::kTarget, "Confusion")) {
            DrawConfusion();
            ImGui::EndTabItem();
        }

        char label[32];
        std::snprintf(label, sizeof(label), "Mistakes (%zu)", result.mistakes.size());
        if (BeginIconTabItem(Icon::kXCircle, label)) {
            DrawMistakes();
            ImGui::EndTabItem();
        }

        if (BeginIconTabItem(Icon::kBrain, "What it learned")) {
            DrawWeights();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::End();
}

void AnalysisPanel::DrawPerClass() {
    const ic::EvaluationResult& evaluation = training_.LastResult().evaluation;
    const std::vector<std::string>& names = dataset_.GetDataset().class_names;

    if (!ImGui::BeginTable("per_class", 9,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                               ImGuiTableFlags_SizingStretchProp)) {
        return;
    }

    ImGui::TableSetupColumn("Class");
    ImGui::TableSetupColumn("Precision", ImGuiTableColumnFlags_WidthFixed, 66.0f);
    ImGui::TableSetupColumn("Recall", ImGuiTableColumnFlags_WidthFixed, 60.0f);
    ImGui::TableSetupColumn("F1", ImGuiTableColumnFlags_WidthFixed, 56.0f);
    ImGui::TableSetupColumn("TP", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("FP", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("FN", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("N", ImGuiTableColumnFlags_WidthFixed, 46.0f);
    ImGui::TableSetupColumn("F1 bar", ImGuiTableColumnFlags_WidthFixed, 90.0f);
    ImGui::TableHeadersRow();

    for (std::size_t label = 0; label < evaluation.per_class.size(); ++label) {
        const ic::ClassMetrics& metrics = evaluation.per_class[label];

        // True positives sit on the diagonal; everything else in the row is a miss for
        // this class and everything else in the column is a false alarm.
        std::size_t false_positive = 0;
        std::size_t false_negative = 0;
        for (std::size_t other = 0; other < evaluation.class_count; ++other) {
            if (other == label) {
                continue;
            }
            false_positive += evaluation.At(other, label);
            false_negative += evaluation.At(label, other);
        }
        const std::size_t true_positive = evaluation.At(label, label);

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(NameOf(names, static_cast<int>(label)));
        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%.3f", metrics.precision);
        ImGui::TableSetColumnIndex(2);
        ImGui::Text("%.3f", metrics.recall);
        ImGui::TableSetColumnIndex(3);
        ImGui::Text("%.3f", metrics.f1);
        ImGui::TableSetColumnIndex(4);
        ImGui::TextColored(kGood, "%zu", true_positive);
        ImGui::TableSetColumnIndex(5);
        if (false_positive > 0) {
            ImGui::TextColored(kBad, "%zu", false_positive);
        } else {
            ImGui::TextDisabled("0");
        }
        ImGui::TableSetColumnIndex(6);
        if (false_negative > 0) {
            ImGui::TextColored(kBad, "%zu", false_negative);
        } else {
            ImGui::TextDisabled("0");
        }
        ImGui::TableSetColumnIndex(7);
        ImGui::TextDisabled("%zu", metrics.support);
        ImGui::TableSetColumnIndex(8);
        ImGui::ProgressBar(metrics.f1, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.55f), "");
    }

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextDisabled("macro");
    ImGui::TableSetColumnIndex(3);
    ImGui::Text("%.3f", evaluation.MacroF1());
    ImGui::TableSetColumnIndex(7);
    ImGui::TextDisabled("%zu", training_.LastResult().test_count);

    ImGui::EndTable();
}

void AnalysisPanel::DrawConfusion() {
    const ic::EvaluationResult& evaluation = training_.LastResult().evaluation;
    const std::vector<std::string>& names = dataset_.GetDataset().class_names;
    const std::size_t classes = evaluation.class_count;

    if (classes == 0 || classes > 24) {
        ImGui::TextDisabled("Too many classes to show as a matrix.");
        return;
    }

    ImGui::TextDisabled("Rows are the true class, columns the prediction.");

    std::size_t largest = 1;
    for (std::size_t value : evaluation.confusion) {
        largest = std::max(largest, value);
    }

    if (!ImGui::BeginTable("confusion", static_cast<int>(classes) + 1,
                           ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }

    ImGui::TableSetupColumn("true \\ pred");
    for (std::size_t i = 0; i < classes; ++i) {
        ImGui::TableSetupColumn(NameOf(names, static_cast<int>(i)));
    }
    ImGui::TableHeadersRow();

    std::size_t worst_actual = 0;
    std::size_t worst_predicted = 0;
    std::size_t worst_count = 0;

    for (std::size_t row = 0; row < classes; ++row) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(NameOf(names, static_cast<int>(row)));

        std::size_t row_total = 0;
        for (std::size_t column = 0; column < classes; ++column) {
            row_total += evaluation.At(row, column);
        }

        for (std::size_t column = 0; column < classes; ++column) {
            ImGui::TableSetColumnIndex(static_cast<int>(column) + 1);

            const std::size_t value = evaluation.At(row, column);
            if (value > 0) {
                const float intensity =
                    static_cast<float>(value) / static_cast<float>(largest);
                const ImVec4 colour = row == column
                                          ? ImVec4(0.18f, 0.55f, 0.31f, 0.25f + intensity * 0.5f)
                                          : ImVec4(0.66f, 0.26f, 0.26f, 0.2f + intensity * 0.5f);
                ImGui::TableSetBgColor(ImGuiTableBgTarget_CellBg, ImGui::GetColorU32(colour));
            }

            if (value == 0) {
                ImGui::TextDisabled("0");
            } else if (row_total > 0) {
                ImGui::Text("%zu", value);
                ImGui::SameLine();
                ImGui::TextDisabled("%.0f%%", 100.0 * static_cast<double>(value) /
                                                  static_cast<double>(row_total));
            } else {
                ImGui::Text("%zu", value);
            }

            if (row != column && value > worst_count) {
                worst_count = value;
                worst_actual = row;
                worst_predicted = column;
            }
        }
    }

    ImGui::EndTable();

    if (worst_count > 0) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        char message[160];
        std::snprintf(message, sizeof(message), "Worst pair: %s taken for %s (%zu times)",
                      NameOf(names, static_cast<int>(worst_actual)),
                      NameOf(names, static_cast<int>(worst_predicted)), worst_count);
        IconText(Icon::kWarning, message);
        ImGui::PopStyleColor();
    }
}

void AnalysisPanel::DrawMistakes() {
    const ic::ExperimentResult& result = training_.LastResult();

    if (result.mistakes.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kGood);
        IconText(Icon::kCheckCircle, "No mistakes on the test set.");
        ImGui::PopStyleColor();
        return;
    }

    ImGui::Text("%zu of %zu test images", result.mistakes.size(), result.test_count);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120.0f);
    ImGui::SliderInt("Show", &max_shown_, 4, 60);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(110.0f);
    ImGui::SliderInt("Size", &thumbnail_, 32, 128);

    if (mistakes_built_for_ != result.model.get() || mistakes_shown_for_ != max_shown_) {
        RebuildMistakeTextures();
    }

    const std::vector<std::string>& names = dataset_.GetDataset().class_names;
    // Wide enough for the longest "was <class>" caption, or "automobile" ran into the
    // next picture.
    float caption = 0.0f;
    for (const std::string& name : names) {
        caption = std::max(caption, ImGui::CalcTextSize(("was " + name).c_str()).x);
    }
    const float cell = std::max(static_cast<float>(thumbnail_), caption) + 22.0f;
    const int columns =
        std::max(1, static_cast<int>(ImGui::GetContentRegionAvail().x / cell));

    if (!ImGui::BeginTable("mistakes", columns)) {
        return;
    }

    for (std::size_t i = 0; i < mistake_textures_.size(); ++i) {
        ImGui::TableNextColumn();

        const ic::Misclassification& mistake = result.mistakes[mistake_indices_[i]];
        if (mistake_textures_[i]->Valid()) {
            ImGui::Image(static_cast<ImTextureID>(mistake_textures_[i]->Id()),
                         ImVec2(static_cast<float>(thumbnail_), static_cast<float>(thumbnail_)));
        }

        ImGui::TextColored(kBad, "%s", NameOf(names, mistake.predicted));
        ImGui::TextDisabled("was %s", NameOf(names, mistake.actual));
    }

    ImGui::EndTable();
}

void AnalysisPanel::DrawWeights() {
    const ic::ExperimentResult& result = training_.LastResult();

    if (!ic::HasClassWeights(*result.model)) {
        ImGui::TextDisabled("%s keeps no per-class weights to show.",
                            result.model->Name().c_str());
        ImGui::TextDisabled("Softmax, linear SVM and MLP do.");
        return;
    }

    if (training_.Spec().feature_kind != ic::FeatureKind::kRawPixels) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        char message[160];
        std::snprintf(message, sizeof(message),
                      "Weights are over %s features, not pixels - read as a pattern",
                      ic::FeatureKindName(training_.Spec().feature_kind));
        IconText(Icon::kWarning, message);
        ImGui::PopStyleColor();
    }

    if (weights_built_for_ != result.model.get()) {
        RebuildWeightTextures();
    }

    ImGui::TextDisabled("Red pulls a class in, blue pushes it away.");

    const std::vector<std::string>& names = dataset_.GetDataset().class_names;
    const int columns =
        std::max(1, static_cast<int>(ImGui::GetContentRegionAvail().x / 104.0f));

    if (!ImGui::BeginTable("weights", columns)) {
        return;
    }

    for (std::size_t i = 0; i < weight_textures_.size(); ++i) {
        ImGui::TableNextColumn();

        if (weight_textures_[i]->Valid()) {
            ImGui::Image(static_cast<ImTextureID>(weight_textures_[i]->Id()),
                         ImVec2(88.0f, 88.0f));
        } else {
            ImGui::TextDisabled("n/a");
        }
        ImGui::TextUnformatted(NameOf(names, static_cast<int>(i)));
    }

    ImGui::EndTable();
}

}  // namespace gui
