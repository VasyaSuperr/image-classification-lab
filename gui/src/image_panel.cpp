#include "image_panel.h"

#include "app_shell.h"
#include "file_dialog.h"
#include "icons.h"
#include "log.h"

#include "ic/dataset.h"
#include "ic/image_io.h"

#include "imgui.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <utility>
#include <vector>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);

ic::AutoCropMode ModeFromIndex(int index) {
    return index == 0 ? ic::AutoCropMode::kObjectBounds : ic::AutoCropMode::kCenterSquare;
}

ic::Rect RectFromCorners(int x0, int y0, int x1, int y1) {
    return ic::Rect{std::min(x0, x1), std::min(y0, y1), std::abs(x1 - x0), std::abs(y1 - y0)};
}

}  // namespace

void ImagePanel::Load(const std::filesystem::path& path) {
    ic::LoadResult result = ic::LoadImage(path);
    if (!result.Ok()) {
        error_ = result.error;
        Log::Instance().Error("image", path.filename().string() + ": " + result.error);
        return;
    }

    std::error_code ec;
    file_bytes_ = std::filesystem::file_size(path, ec);

    path_ = path;
    original_ = std::move(result.image);
    current_ = original_;
    ++version_;
    texture_.Upload(current_);
    selection_ = ic::Rect{};
    error_.clear();
    RefreshPreview();

    char message[160];
    std::snprintf(message, sizeof(message), "%s · %d x %d x %d",
                  path.filename().string().c_str(), current_.width, current_.height,
                  current_.channels);
    Log::Instance().Info("image", message);
}

void ImagePanel::RefreshPreview() {
    if (current_.Empty() || !model_.Ready()) {
        preview_.Reset();
        preview_size_ = 0;
        return;
    }

    const ic::PreprocessSpec& spec = model_.Preprocess();
    preview_.Upload(ic::ApplyPreprocess(current_, spec));
    preview_size_ = spec.size;
    preview_channels_ = spec.Channels();
}

void ImagePanel::Apply(const ic::Rect& rect) {
    ic::Image cropped = ic::Crop(current_, rect);
    if (cropped.Empty()) {
        return;
    }

    current_ = std::move(cropped);
    ++version_;
    texture_.Upload(current_);
    selection_ = ic::Rect{};
    RefreshPreview();

    char message[96];
    std::snprintf(message, sizeof(message), "cropped to %d x %d", current_.width,
                  current_.height);
    Log::Instance().Info("crop", message);
}

void ImagePanel::Draw() {
    if (!ImGui::Begin(AppShell::kImage)) {
        ImGui::End();
        return;
    }

    DrawToolbar();

    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kBad);
        IconText(Icon::kXCircle, error_.c_str());
        ImGui::PopStyleColor();
    }

    if (!texture_.Valid()) {
        ImGui::TextDisabled("No image loaded.");
        ImGui::End();
        return;
    }

    ImGui::Separator();
    DrawFileInfo();
    ImGui::Separator();
    DrawPrediction();
    ImGui::Separator();
    DrawCanvas();

    ImGui::End();
}

void ImagePanel::DrawToolbar() {
    if (IconButton(Icon::kImage, "Open...")) {
        if (const auto chosen = OpenImageDialog()) {
            Load(*chosen);
        }
    }

    if (!texture_.Valid()) {
        ImGui::SameLine();
        ImGui::TextDisabled("or drop a file onto the window");
        return;
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(selection_.Empty());
    if (IconButton(Icon::kCrop, "Apply")) {
        Apply(selection_);
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    if (IconButton(Icon::kRefresh, "Reset")) {
        current_ = original_;
        texture_.Upload(current_);
        selection_ = ic::Rect{};
        RefreshPreview();
    }

    const char* modes[] = {"Object bounds", "Centre square"};
    ImGui::SetNextItemWidth(140.0f);
    ImGui::Combo("##mode", &auto_mode_index_, modes, IM_ARRAYSIZE(modes));

    ImGui::SameLine();
    if (IconSmallButton(Icon::kTarget, "Auto select")) {
        selection_ = ic::AutoCropBounds(current_, ModeFromIndex(auto_mode_index_), threshold_);
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(selection_.Empty());
    if (IconSmallButton(Icon::kXCircle, "Clear")) {
        selection_ = ic::Rect{};
    }
    ImGui::EndDisabled();

    if (ModeFromIndex(auto_mode_index_) == ic::AutoCropMode::kObjectBounds) {
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderInt("Threshold", &threshold_, 1, 200);
    }
}

void ImagePanel::DrawFileInfo() {
    if (!ImGui::BeginTable("file", 2, ImGuiTableFlags_SizingStretchProp)) {
        return;
    }

    const auto row = [](const char* key, const char* format, ...) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextDisabled("%s", key);
        ImGui::TableSetColumnIndex(1);

        va_list args;
        va_start(args, format);
        ImGui::TextV(format, args);
        va_end(args);
    };

    row("File", "%s", path_.filename().string().c_str());
    row("On disk", "%.1f KB", static_cast<double>(file_bytes_) / 1024.0);
    row("Source", "%d x %d x %d", original_.width, original_.height, original_.channels);

    if (current_.width != original_.width || current_.height != original_.height) {
        row("After crop", "%d x %d", current_.width, current_.height);
    }

    if (preview_size_ > 0) {
        row("Model sees", "%d x %d x %d", preview_size_, preview_size_, preview_channels_);
    }

    if (!selection_.Empty()) {
        row("Selection", "%d x %d at %d, %d", selection_.width, selection_.height,
            selection_.x, selection_.y);
    }

    ImGui::EndTable();
}

void ImagePanel::DrawPrediction() {
    if (!model_.Ready()) {
        ImGui::TextDisabled("Train or load a model to classify this image.");
        return;
    }

    if (preview_size_ != model_.Preprocess().size) {
        RefreshPreview();
    }

    const ic::Prediction prediction = model_.Classify(current_);
    if (prediction.scores.empty()) {
        return;
    }

    const std::vector<std::string>& names = model_.ClassNames();
    const auto name_of = [&names](std::size_t index) {
        return index < names.size() ? names[index].c_str() : "?";
    };

    ImGui::BeginGroup();
    if (preview_.Valid()) {
        ImGui::Image(static_cast<ImTextureID>(preview_.Id()), ImVec2(64.0f, 64.0f));
        ImGui::TextDisabled("input");
    }
    ImGui::EndGroup();
    ImGui::SameLine();

    ImGui::BeginGroup();
    ImGui::PushStyleColor(ImGuiCol_Text, kGood);
    IconText(Icon::kTarget, name_of(static_cast<std::size_t>(prediction.label)));
    ImGui::PopStyleColor();
    ImGui::TextDisabled("%s", model_.Description().c_str());

    // Scores rank higher-is-better but are not probabilities for every model, so the
    // bars are normalised for display instead of being labelled as percentages.
    std::vector<std::size_t> order(prediction.scores.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&prediction](std::size_t a, std::size_t b) {
        return prediction.scores[a] > prediction.scores[b];
    });

    const float highest = prediction.scores[order.front()];
    const float lowest = prediction.scores[order.back()];
    const float span = highest - lowest;

    const std::size_t shown = std::min<std::size_t>(order.size(), 5);
    if (ImGui::BeginTable("scores", 3, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, 96.0f);
        ImGui::TableSetupColumn("bar");
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 52.0f);

        for (std::size_t i = 0; i < shown; ++i) {
            const std::size_t index = order[i];
            const float fraction =
                span > 0.0f ? (prediction.scores[index] - lowest) / span : 1.0f;

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (i == 0) {
                ImGui::TextUnformatted(name_of(index));
            } else {
                ImGui::TextDisabled("%s", name_of(index));
            }

            ImGui::TableSetColumnIndex(1);
            if (i == 0) {
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, kGood);
            }
            ImGui::ProgressBar(fraction, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.6f), "");
            if (i == 0) {
                ImGui::PopStyleColor();
            }

            ImGui::TableSetColumnIndex(2);
            ImGui::TextDisabled("%.3f", prediction.scores[index]);
        }

        ImGui::EndTable();
    }
    ImGui::EndGroup();
}

void ImagePanel::DrawCanvas() {
    const ImVec2 available = ImGui::GetContentRegionAvail();
    if (available.x <= 0.0f || available.y <= 0.0f) {
        return;
    }

    const float scale = std::min(available.x / static_cast<float>(texture_.Width()),
                                 available.y / static_cast<float>(texture_.Height()));
    const ImVec2 size(texture_.Width() * scale, texture_.Height() * scale);
    const ImVec2 origin = ImGui::GetCursorScreenPos();

    // An invisible button rather than ImGui::Image: an image is not an interactive
    // item, so ImGui would treat a drag across it as a drag of the window itself.
    ImGui::InvisibleButton("canvas", size);

    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    draw_list->AddImage(static_cast<ImTextureID>(texture_.Id()), origin,
                        ImVec2(origin.x + size.x, origin.y + size.y));

    const auto to_image = [&](ImVec2 screen) {
        const int x = static_cast<int>((screen.x - origin.x) / scale);
        const int y = static_cast<int>((screen.y - origin.y) / scale);
        return std::pair<int, int>{std::clamp(x, 0, current_.width),
                                   std::clamp(y, 0, current_.height)};
    };

    const ImVec2 mouse = ImGui::GetIO().MousePos;

    if (ImGui::IsItemActivated()) {
        const auto [x, y] = to_image(mouse);
        drag_origin_x_ = x;
        drag_origin_y_ = y;
    }

    if (ImGui::IsItemActive()) {
        const auto [x, y] = to_image(mouse);
        selection_ = RectFromCorners(drag_origin_x_, drag_origin_y_, x, y);
    }

    if (ImGui::IsItemHovered()) {
        const auto [x, y] = to_image(mouse);
        ImGui::SetTooltip("%d, %d", x, y);
    }

    if (selection_.Empty()) {
        return;
    }

    const ImVec2 top_left(origin.x + selection_.x * scale, origin.y + selection_.y * scale);
    const ImVec2 bottom_right(origin.x + (selection_.x + selection_.width) * scale,
                              origin.y + (selection_.y + selection_.height) * scale);

    draw_list->AddRectFilled(top_left, bottom_right, IM_COL32(255, 190, 40, 40));
    draw_list->AddRect(top_left, bottom_right, IM_COL32(255, 190, 40, 255), 0.0f, 0, 2.0f);
}

}  // namespace gui
