#include "dataset_panel.h"

#include "app_shell.h"
#include "file_dialog.h"
#include "help.h"
#include "icons.h"
#include "log.h"

#include "imgui.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>

namespace gui {
namespace {

constexpr int kSizeOptions[] = {16, 24, 32, 48, 64};

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);

void KeyValue(const char* key, const char* format, ...) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextDisabled("%s", key);
    ImGui::TableSetColumnIndex(1);

    va_list args;
    va_start(args, format);
    ImGui::TextV(format, args);
    va_end(args);
}

}  // namespace

void DatasetPanel::Load(const std::filesystem::path& root) {
    root_ = root;
    StartLoad();
}

void DatasetPanel::StartLoad() {
    if (root_.empty()) {
        return;
    }
    if (loading_) {
        reload_queued_ = true;
        return;
    }

    error_.clear();
    skipped_.clear();
    loading_ = true;

    format_ = ic::DetectFormat(root_);
    Log::Instance().Info("scan", root_.filename().string() + " (" +
                                     ic::DatasetFormatName(format_) + ")");

    const std::filesystem::path root = root_;
    const ic::PreprocessSpec spec = spec_;
    pending_spec_ = spec_;
    const std::size_t limit = static_cast<std::size_t>(max_per_class_);
    const bool cached = use_cache_;
    // The worker reports the cache hit through the result rather than writing a member,
    // which would race with the interface reading it every frame.
    pending_ = std::async(std::launch::async, [root, spec, limit, cached] {
        return cached ? ic::LoadDatasetCached(root, spec, limit, "cache")
                      : ic::LoadAnyDataset(root, spec, limit);
    });
}

void DatasetPanel::CollectFinishedLoad() {
    if (open_requested_) {
        open_requested_ = false;
        if (const auto chosen = OpenDirectoryDialog()) {
            Load(*chosen);
        }
    }

    if (!loading_ || !pending_.valid()) {
        return;
    }
    if (pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }

    ic::DatasetLoadResult result = pending_.get();
    loading_ = false;
    if (reload_queued_) {
        // This result was prepared with settings that have since changed.
        reload_queued_ = false;
        StartLoad();
        return;
    }

    if (!result.Ok()) {
        error_ = result.error;
        dataset_ = ic::Dataset{};
        previews_.clear();
        Log::Instance().Error("load", result.error);
        return;
    }

    dataset_ = std::move(result.dataset);
    loaded_spec_ = pending_spec_;
    stats_ = result.stats;
    cache_hit_ = result.from_cache;
    skipped_ = std::move(result.skipped);
    RebuildPreviews();

    char message[176];
    std::snprintf(message, sizeof(message), "%zu images in %zu classes in %.0f ms%s",
                  dataset_.samples.size(), dataset_.ClassCount(), stats_.load_milliseconds,
                  cache_hit_ ? " (cache)" : "");
    Log::Instance().Ok("load", message);

    for (const std::string& name : skipped_) {
        Log::Instance().Warn("skip", name);
    }
}

void DatasetPanel::RebuildPreviews() {
    previews_.clear();

    for (std::size_t label = 0; label < dataset_.class_names.size(); ++label) {
        auto first = std::find_if(dataset_.samples.begin(), dataset_.samples.end(),
                                  [label](const ic::Sample& sample) {
                                      return static_cast<std::size_t>(sample.label) == label;
                                  });

        auto texture = std::make_unique<Texture>();
        if (first != dataset_.samples.end()) {
            texture->Upload(first->image);
        }
        previews_.push_back(std::move(texture));
    }
}

void DatasetPanel::Draw() {
    CollectFinishedLoad();

    if (!ImGui::Begin(AppShell::kDataset)) {
        ImGui::End();
        return;
    }

    DrawControls();
    ImGui::Separator();
    DrawPreprocessing();
    ImGui::Separator();

    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.97f, 0.44f, 0.44f, 1.0f));
        IconText(Icon::kXCircle, error_.c_str());
        ImGui::PopStyleColor();
    }

    if (dataset_.Empty()) {
        ImGui::TextDisabled("No dataset loaded.");
        ImGui::TextDisabled("Each subfolder of the chosen folder is one class.");
        ImGui::End();
        return;
    }

    DrawClassTable();
    ImGui::Separator();
    DrawSummary();

    ImGui::End();
}

void DatasetPanel::DrawControls() {
    ImGui::BeginDisabled(loading_);
    if (IconButton(Icon::kFolder, "Load folder...")) {
        open_requested_ = true;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(root_.empty());
    if (IconButton(Icon::kRefresh, "Reload")) {
        StartLoad();
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();

    if (loading_) {
        ImGui::SameLine();
        ImGui::TextDisabled("loading...");
    } else if (!root_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", root_.filename().string().c_str());
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", root_.string().c_str());
        }
        ImGui::SameLine();
        IconText(Icon::kDatabase, ic::DatasetFormatName(format_),
                 ImGui::GetColorU32(ImGuiCol_TextDisabled));
    }
}

void DatasetPanel::DrawPreprocessing() {
    char label[16];
    std::snprintf(label, sizeof(label), "%d px", kSizeOptions[size_index_]);
    // A setting takes effect at once: the images in memory are prepared again (the cache
    // makes a repeat instant), so what is on screen is always what the models get.
    bool changed = false;

    ImGui::SetNextItemWidth(92.0f);
    if (ImGui::BeginCombo("Input size", label)) {
        for (int i = 0; i < IM_ARRAYSIZE(kSizeOptions); ++i) {
            char item[16];
            std::snprintf(item, sizeof(item), "%d px", kSizeOptions[i]);
            if (ImGui::Selectable(item, size_index_ == i) && size_index_ != i) {
                size_index_ = i;
                spec_.size = kSizeOptions[i];
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    HelpMarker("data.size");

    changed |= ImGui::Checkbox("Greyscale", &spec_.grayscale);
    HelpMarker("data.greyscale");
    ImGui::SameLine();
    changed |= ImGui::Checkbox("Equalise", &spec_.equalize);
    HelpMarker("data.equalize");

    // MNIST and CIFAR run to tens of thousands of images; a per-class cap keeps the
    // classes balanced while making a first pass finish in seconds.
    ImGui::SetNextItemWidth(134.0f);
    ImGui::SliderInt("Per class", &max_per_class_, 0, 2000,
                     max_per_class_ == 0 ? "all" : "%d");
    // On release, not on every frame of the drag.
    changed |= ImGui::IsItemDeactivatedAfterEdit();
    HelpMarker("data.per_class");
    if (changed) {
        StartLoad();
    }
    ImGui::Checkbox("Use cache", &use_cache_);
    HelpMarker("data.cache");
    if (cache_hit_ && !dataset_.Empty()) {
        ImGui::SameLine();
        IconText(Icon::kZap, "cached", ImGui::GetColorU32(ImVec4(0.29f, 0.87f, 0.50f, 1.0f)));
    }

    // The chain is spelled out because the samples in memory no longer resemble the
    // files on disk, and every step here changes what every classifier sees.
    ImGui::TextDisabled("decode");
    ImGui::SameLine(0.0f, 4.0f);
    DrawIcon(Icon::kChevronRight, ImGui::GetColorU32(ImGuiCol_TextDisabled),
             ImGui::GetTextLineHeight() * 0.8f);
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextDisabled("%d ch", spec_.Channels());
    ImGui::SameLine(0.0f, 4.0f);
    DrawIcon(Icon::kChevronRight, ImGui::GetColorU32(ImGuiCol_TextDisabled),
             ImGui::GetTextLineHeight() * 0.8f);
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextDisabled("resize %d", spec_.size);
    if (spec_.equalize) {
        ImGui::SameLine(0.0f, 4.0f);
        DrawIcon(Icon::kChevronRight, ImGui::GetColorU32(ImGuiCol_TextDisabled),
                 ImGui::GetTextLineHeight() * 0.8f);
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::TextDisabled("equalise");
    }
    ImGui::SameLine(0.0f, 4.0f);
    DrawIcon(Icon::kChevronRight, ImGui::GetColorU32(ImGuiCol_TextDisabled),
             ImGui::GetTextLineHeight() * 0.8f);
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::Text("%d floats", spec_.FeatureCount());
}

void DatasetPanel::DrawClassTable() {
    const std::vector<std::size_t> counts = dataset_.CountsPerClass();
    const auto [smallest, largest] = std::minmax_element(counts.begin(), counts.end());

    if (ImGui::BeginTable("classes", 5,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                              ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 40.0f);
        // The name gets the spare width: in the narrow default column fixed-width bars
        // left it so little that "triangle" and "square" were cut off.
        ImGui::TableSetupColumn("Class", ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableSetupColumn("Images", ImGuiTableColumnFlags_WidthFixed, 44.0f);
        ImGui::TableSetupColumn("%", ImGuiTableColumnFlags_WidthFixed, 26.0f);
        ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableHeadersRow();

        for (std::size_t i = 0; i < dataset_.class_names.size(); ++i) {
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            if (i < previews_.size() && previews_[i]->Valid()) {
                ImGui::Image(static_cast<ImTextureID>(previews_[i]->Id()),
                             ImVec2(34.0f, 34.0f));
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(dataset_.class_names[i].c_str());

            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%zu", counts[i]);

            ImGui::TableSetColumnIndex(3);
            ImGui::TextDisabled("%.0f", 100.0 * static_cast<double>(counts[i]) /
                                            static_cast<double>(dataset_.samples.size()));

            ImGui::TableSetColumnIndex(4);
            ImGui::ProgressBar(static_cast<float>(counts[i]) / static_cast<float>(*largest),
                               ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.55f), "");
        }

        ImGui::EndTable();
    }

    if (*smallest * 2 < *largest) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        char message[96];
        std::snprintf(message, sizeof(message), "Imbalanced: %zu vs %zu", *smallest, *largest);
        IconText(Icon::kWarning, message);
        ImGui::PopStyleColor();
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, kGood);
        IconText(Icon::kCheckCircle, "Classes are balanced");
        ImGui::PopStyleColor();
    }

    if (!skipped_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        char message[96];
        std::snprintf(message, sizeof(message), "%zu files skipped", skipped_.size());
        IconText(Icon::kWarning, message);
        ImGui::PopStyleColor();

        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            for (const std::string& name : skipped_) {
                ImGui::TextUnformatted(name.c_str());
            }
            ImGui::EndTooltip();
        }
    }
}

void DatasetPanel::DrawSummary() {
    if (!ImGui::BeginTable("summary", 2, ImGuiTableFlags_SizingStretchProp)) {
        return;
    }

    KeyValue("Images", "%zu", dataset_.samples.size());
    KeyValue("Classes", "%zu", dataset_.ClassCount());
    KeyValue("Model input", "%d x %d x %d", spec_.size, spec_.size, spec_.Channels());
    KeyValue("Features", "%d", spec_.FeatureCount());

    if (stats_.max_width > 0) {
        if (stats_.min_width == stats_.max_width && stats_.min_height == stats_.max_height) {
            KeyValue("Source size", "%d x %d", stats_.max_width, stats_.max_height);
        } else {
            KeyValue("Source size", "%d-%d x %d-%d", stats_.min_width, stats_.max_width,
                     stats_.min_height, stats_.max_height);
        }
    }

    const double in_memory = static_cast<double>(dataset_.samples.size()) *
                             spec_.FeatureCount() / (1024.0 * 1024.0);
    KeyValue("In memory", "%.2f MB", in_memory);
    KeyValue("On disk", "%.2f MB",
             static_cast<double>(stats_.bytes_on_disk) / (1024.0 * 1024.0));
    KeyValue("Load time", "%.0f ms", stats_.load_milliseconds);

    ImGui::EndTable();
}

}  // namespace gui
