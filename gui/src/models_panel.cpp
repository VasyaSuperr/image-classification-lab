#include "models_panel.h"

#include "app_shell.h"
#include "icons.h"
#include "log.h"

#include "imgui.h"

#include <cstdio>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);

// Model names become file names, so anything that cannot appear in one is replaced.
std::string SanitiseName(const std::string& name) {
    std::string safe;
    safe.reserve(name.size());
    for (char c : name) {
        const bool illegal = c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
                             c == '"' || c == '<' || c == '>' || c == '|';
        safe.push_back(illegal ? '_' : c);
    }
    return safe;
}

}  // namespace

ModelsPanel::ModelsPanel(const DatasetPanel& dataset_panel,
                         const TrainingPanel& training_panel, ActiveModel& active_model)
    : dataset_(dataset_panel),
      training_(training_panel),
      active_(active_model),
      directory_("models") {}

void ModelsPanel::Refresh() {
    models_ = ic::ListModels(directory_);
    listed_ = true;
}

void ModelsPanel::SaveCurrent() {
    error_.clear();
    status_.clear();

    const ic::ExperimentResult& result = training_.LastResult();
    if (!result.Ok() || !result.model) {
        error_ = "run an experiment first";
        return;
    }

    std::string name = name_buffer_;
    if (name.empty()) {
        name = training_.LastCaption();
    }
    const std::string safe = SanitiseName(name);
    if (safe.empty()) {
        error_ = "give the model a name";
        return;
    }

    ic::ModelManifest manifest;
    manifest.classifier = ic::ClassifierKindName(training_.Spec().classifier_kind);
    manifest.features = ic::FeatureKindName(training_.Spec().feature_kind);
    manifest.dataset = dataset_.DatasetName();
    manifest.class_names = dataset_.GetDataset().class_names;
    manifest.accuracy = result.evaluation.accuracy;
    manifest.macro_f1 = result.evaluation.MacroF1();
    manifest.input_size = dataset_.Spec().size;
    manifest.grayscale = dataset_.Spec().grayscale;
    manifest.equalize = dataset_.Spec().equalize;
    manifest.feature_count = static_cast<std::size_t>(dataset_.Spec().FeatureCount());

    std::string error;
    if (!ic::SaveModel(directory_, safe, *result.model, manifest, &error,
                       result.extractor.get())) {
        error_ = error;
        Log::Instance().Error("save", error);
        return;
    }

    status_ = "saved " + safe;
    Log::Instance().Ok("save", safe);
    Refresh();
}

void ModelsPanel::LoadSelected(const ic::SavedModel& model) {
    error_.clear();
    status_.clear();
    warning_.clear();

    std::unique_ptr<ic::Classifier> classifier;
    std::unique_ptr<ic::FeatureExtractor> extractor;
    std::string error;
    if (!ic::LoadModel(model.manifest_path, loaded_manifest_, classifier, &error,
                       &extractor)) {
        error_ = error;
        Log::Instance().Error("load", error);
        return;
    }

    loaded_model_ = std::move(classifier);

    // A saved model carries the preprocessing it was trained with, so classifying a new
    // image does not depend on whatever the dataset panel happens to be set to.
    active_.Set(loaded_model_, std::move(extractor), ic::ManifestPreprocess(loaded_manifest_),
                loaded_manifest_.class_names,
                loaded_manifest_.classifier + " on " + loaded_manifest_.features);

    status_ = "loaded " + loaded_manifest_.name;
    Log::Instance().Ok("load", loaded_manifest_.name);

    // Nothing stops loading an MNIST model with CIFAR-10 open, and it will still answer;
    // say so, or its digits would be read as the dataset's classes.
    const ic::Dataset& dataset = dataset_.GetDataset();
    if (!dataset.Empty() && dataset.class_names != loaded_manifest_.class_names) {
        warning_ = "It knows other classes than " + dataset_.DatasetName() +
                   ": open the dataset it was trained on to check its answers.";
        Log::Instance().Warn("load", loaded_manifest_.name + " was trained on other classes than " +
                                         dataset_.DatasetName());
    }
}

void ModelsPanel::DeleteSelected(const ic::SavedModel& model) {
    error_.clear();
    status_.clear();

    const std::string name = model.manifest.name;
    std::string error;
    if (!ic::DeleteModel(model, &error)) {
        error_ = error;
        return;
    }

    status_ = "deleted " + name;
    Log::Instance().Warn("delete", name);
    Refresh();
}

void ModelsPanel::Draw() {
    if (!listed_) {
        Refresh();
    }

    if (!ImGui::Begin(AppShell::kModels)) {
        ImGui::End();
        return;
    }

    // A run made after loading replaces the active model; the note about the loaded one
    // would then describe a model that no longer answers anything.
    if (loaded_model_ && active_.Model() != loaded_model_) {
        loaded_model_.reset();
        status_.clear();
        warning_.clear();
    }

    const bool can_save = training_.LastResult().Ok() && training_.LastResult().model;

    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint("##name", "model name", name_buffer_, sizeof(name_buffer_));

    ImGui::BeginDisabled(!can_save);
    if (IconButton(Icon::kSave, "Save current")) {
        SaveCurrent();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (IconButton(Icon::kRefresh, "Refresh")) {
        Refresh();
    }

    if (!can_save) {
        ImGui::TextDisabled("Run an experiment to have something to save.");
    }
    if (!status_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kGood);
        IconText(Icon::kCheckCircle, status_.c_str());
        ImGui::PopStyleColor();
    }
    if (!warning_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        ImGui::PushTextWrapPos(0.0f);
        IconText(Icon::kInfo, warning_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kBad);
        IconText(Icon::kXCircle, error_.c_str());
        ImGui::PopStyleColor();
    }

    if (loaded_model_) {
        ImGui::Separator();
        IconText(Icon::kUpload, loaded_manifest_.name.c_str());
        ImGui::TextDisabled("%s on %s · %zu classes · %d px",
                            loaded_manifest_.classifier.c_str(),
                            loaded_manifest_.features.c_str(),
                            loaded_manifest_.class_names.size(), loaded_manifest_.input_size);
    }

    ImGui::Separator();

    if (models_.empty()) {
        ImGui::TextDisabled("No saved models in %s", directory_.string().c_str());
        ImGui::End();
        return;
    }

    if (!ImGui::BeginTable("models", 4,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                               ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY)) {
        ImGui::End();
        return;
    }

    ImGui::TableSetupColumn("Name");
    ImGui::TableSetupColumn("Acc", ImGuiTableColumnFlags_WidthFixed, 48.0f);
    ImGui::TableSetupColumn("KB", ImGuiTableColumnFlags_WidthFixed, 48.0f);
    ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 58.0f);
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();

    const ic::SavedModel* to_load = nullptr;
    const ic::SavedModel* to_delete = nullptr;

    for (const ic::SavedModel& model : models_) {
        ImGui::PushID(model.manifest_path.string().c_str());
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(model.manifest.name.c_str());
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::Text("%s on %s", model.manifest.classifier.c_str(),
                        model.manifest.features.c_str());
            ImGui::TextDisabled("dataset: %s", model.manifest.dataset.c_str());
            ImGui::TextDisabled("input: %d px %s", model.manifest.input_size,
                                model.manifest.grayscale ? "grey" : "colour");
            ImGui::TextDisabled("macro F1: %.3f", model.manifest.macro_f1);
            ImGui::TextDisabled("saved: %s", model.manifest.created.c_str());
            ImGui::EndTooltip();
        }

        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%.0f%%", model.manifest.accuracy * 100.0f);

        ImGui::TableSetColumnIndex(2);
        ImGui::TextDisabled("%.0f", static_cast<double>(model.manifest.weights_bytes) / 1024.0);

        ImGui::TableSetColumnIndex(3);
        if (IconSmallButton(Icon::kUpload, "")) {
            to_load = &model;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Load");
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (IconSmallButton(Icon::kTrash, "")) {
            ImGui::OpenPopup("confirm_delete");
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Delete");
        }

        if (ImGui::BeginPopup("confirm_delete")) {
            ImGui::Text("Delete %s?", model.manifest.name.c_str());
            ImGui::TextDisabled("The weights file goes too.");
            if (IconButton(Icon::kTrash, "Delete")) {
                to_delete = &model;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancel")) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        ImGui::PopID();
    }

    ImGui::EndTable();

    // Applied after the loop so the list is not mutated while it is being drawn.
    if (to_load != nullptr) {
        LoadSelected(*to_load);
    } else if (to_delete != nullptr) {
        DeleteSelected(*to_delete);
    }

    ImGui::End();
}

}  // namespace gui
