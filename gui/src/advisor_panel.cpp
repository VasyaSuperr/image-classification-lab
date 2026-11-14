#include "advisor_panel.h"

#include "app_shell.h"
#include "file_dialog.h"
#include "icons.h"
#include "log.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImU32 kFrontColour = IM_COL32(74, 222, 128, 255);
const ImU32 kDominatedColour = IM_COL32(120, 128, 140, 170);
const ImU32 kPickColour = IM_COL32(250, 204, 21, 255);

std::string EntryName(const ic::AdvisorEntry& e) {
    return std::string(ic::FeatureKindName(e.feature_kind)) + " + " +
           ic::ClassifierKindName(e.classifier_kind);
}

std::string FormatMs(double ms) {
    char buffer[32];
    if (ms >= 60000.0) {
        std::snprintf(buffer, sizeof(buffer), "%.1f min", ms / 60000.0);
    } else if (ms >= 1000.0) {
        std::snprintf(buffer, sizeof(buffer), "%.1f s", ms / 1000.0);
    } else if (ms >= 1.0) {
        std::snprintf(buffer, sizeof(buffer), "%.1f ms", ms);
    } else if (ms >= 0.01) {
        std::snprintf(buffer, sizeof(buffer), "%.0f us", ms * 1000.0);
    } else {
        // Linear models classify an image in a fraction of a microsecond; rounding
        // that to "0 us" would make them look free.
        std::snprintf(buffer, sizeof(buffer), "%.2f us", ms * 1000.0);
    }
    return buffer;
}

}  // namespace

AdvisorPanel::AdvisorPanel(TrainingPanel& training_panel) : training_(training_panel) {}

const std::vector<ic::AdvisorEntry>& AdvisorPanel::Entries() const {
    return source_ == Source::kCsv ? csv_entries_ : session_entries_;
}

void AdvisorPanel::LoadCsv() {
    const auto path = OpenCsvDialog();
    if (!path) {
        return;
    }

    std::ifstream in(*path);
    std::stringstream text;
    text << in.rdbuf();

    std::vector<ic::AdvisorEntry> entries;
    if (!in || !ic::AdvisorEntriesFromCsv(text.str(), entries)) {
        error_ = "not a benchmark CSV: " + path->filename().string();
        Log::Instance().Error("advisor", error_);
        return;
    }

    error_.clear();
    csv_entries_ = std::move(entries);
    csv_name_ = path->filename().string();
    source_ = Source::kCsv;
    selected_ = -1;
    Log::Instance().Ok("advisor", csv_name_ + ", " + std::to_string(csv_entries_.size()) +
                                      " combinations");
}

void AdvisorPanel::DrawWeights() {
    struct Preset {
        const char* label;
        Icon icon;
        ic::AdvisorWeights weights;
    };
    // Accuracy keeps full weight in every preset. With it at half, "Fast" put a 36%
    // model first on CIFAR-10: speed on a log scale spans orders of magnitude and
    // outvoted a 30-point accuracy gap, which is the right arithmetic and bad advice.
    static const Preset kPresets[] = {
        {"Accuracy", Icon::kTarget, {1.0f, 0.0f, 0.0f, 0.0f}},
        {"Balanced", Icon::kScale, {1.0f, 0.5f, 0.3f, 0.3f}},
        {"Fast", Icon::kZap, {1.0f, 1.0f, 0.2f, 0.0f}},
        {"Compact", Icon::kDatabase, {1.0f, 0.3f, 0.0f, 1.0f}},
    };

    for (std::size_t i = 0; i < std::size(kPresets); ++i) {
        if (i > 0) {
            ImGui::SameLine();
        }
        if (IconSmallButton(kPresets[i].icon, kPresets[i].label)) {
            weights_ = kPresets[i].weights;
            selected_ = -1;
        }
    }

    const float width = 150.0f;
    bool changed = false;
    ImGui::SetNextItemWidth(width);
    changed |= ImGui::SliderFloat("Accuracy", &weights_.accuracy, 0.0f, 1.0f, "%.2f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(width);
    changed |= ImGui::SliderFloat("Prediction speed", &weights_.predict_speed, 0.0f, 1.0f, "%.2f");
    ImGui::SetNextItemWidth(width);
    changed |= ImGui::SliderFloat("Training speed", &weights_.train_speed, 0.0f, 1.0f, "%.2f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(width);
    changed |= ImGui::SliderFloat("Small model", &weights_.small_model, 0.0f, 1.0f, "%.2f");
    if (changed) {
        selected_ = -1;
    }
}

void AdvisorPanel::DrawTable(const std::vector<ic::Recommendation>& ranked) {
    const std::vector<ic::AdvisorEntry>& entries = Entries();
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                                  ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY;
    const float height = std::min(ImGui::GetTextLineHeightWithSpacing() * 8.5f,
                                  ImGui::GetContentRegionAvail().y * 0.45f);
    if (!ImGui::BeginTable("advice", 8, flags, ImVec2(0.0f, height))) {
        return;
    }

    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 22.0f);
    ImGui::TableSetupColumn("Combination", ImGuiTableColumnFlags_WidthStretch, 3.0f);
    ImGui::TableSetupColumn("Score", ImGuiTableColumnFlags_WidthStretch, 1.4f);
    ImGui::TableSetupColumn("Accuracy");
    ImGui::TableSetupColumn("Per image");
    ImGui::TableSetupColumn("Training");
    ImGui::TableSetupColumn("Size");
    ImGui::TableSetupColumn("Front", ImGuiTableColumnFlags_WidthFixed, 40.0f);
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();

    for (std::size_t rank = 0; rank < ranked.size(); ++rank) {
        const ic::Recommendation& r = ranked[rank];
        const ic::AdvisorEntry& e = entries[r.entry];
        ImGui::PushID(static_cast<int>(r.entry));
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex(0);
        ImGui::Text("%zu", rank + 1);

        ImGui::TableSetColumnIndex(1);
        const bool is_selected = static_cast<int>(r.entry) == selected_ ||
                                 (selected_ < 0 && rank == 0);
        if (ImGui::Selectable(EntryName(e).c_str(), is_selected,
                              ImGuiSelectableFlags_SpanAllColumns)) {
            selected_ = static_cast<int>(r.entry);
        }

        ImGui::TableSetColumnIndex(2);
        char score[16];
        std::snprintf(score, sizeof(score), "%.2f", r.score);
        ImGui::ProgressBar(r.score, ImVec2(-1.0f, 0.0f), score);

        ImGui::TableSetColumnIndex(3);
        if (e.accuracy_stddev > 0.0f) {
            ImGui::Text("%.1f%% +/-%.1f", e.accuracy * 100.0f, e.accuracy_stddev * 100.0f);
        } else {
            ImGui::Text("%.1f%%", e.accuracy * 100.0f);
        }

        ImGui::TableSetColumnIndex(4);
        ImGui::TextUnformatted(FormatMs(e.predict_ms_per_image).c_str());
        ImGui::TableSetColumnIndex(5);
        ImGui::TextUnformatted(FormatMs(e.fit_ms).c_str());
        ImGui::TableSetColumnIndex(6);
        ImGui::Text(e.model_kb >= 1024.0 ? "%.1f MB" : "%.0f KB",
                    e.model_kb >= 1024.0 ? e.model_kb / 1024.0 : e.model_kb);

        ImGui::TableSetColumnIndex(7);
        if (r.pareto) {
            DrawIcon(Icon::kCheck, kFrontColour);
        }
        ImGui::PopID();
    }

    ImGui::EndTable();
}

void AdvisorPanel::DrawScatter(const std::vector<ic::Recommendation>& ranked) {
    const std::vector<ic::AdvisorEntry>& entries = Entries();
    ImGui::TextDisabled("Accuracy against time to classify one image (log scale); "
                        "green is the Pareto front");

    // The plot is always the last thing in its column, so it takes what is left.
    const ImVec2 size(ImGui::GetContentRegionAvail().x,
                      std::max(140.0f, ImGui::GetContentRegionAvail().y - 4.0f));
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("scatter", size);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* draw = ImGui::GetWindowDrawList();

    const float pad_left = 44.0f;
    const float pad_bottom = 18.0f;
    const ImVec2 plot_min(origin.x + pad_left, origin.y + 4.0f);
    const ImVec2 plot_max(origin.x + size.x - 8.0f, origin.y + size.y - pad_bottom);
    draw->AddRectFilled(plot_min, plot_max, ImGui::GetColorU32(ImGuiCol_FrameBg));

    double x_low = 1e300, x_high = -1e300;
    float y_low = 1.0f, y_high = 0.0f;
    for (const ic::AdvisorEntry& e : entries) {
        const double x = std::log10(std::max(e.predict_ms_per_image, 1e-4));
        x_low = std::min(x_low, x);
        x_high = std::max(x_high, x);
        y_low = std::min(y_low, e.accuracy);
        y_high = std::max(y_high, e.accuracy);
    }
    if (x_high - x_low < 1e-6) {
        x_low -= 0.5;
        x_high += 0.5;
    }
    y_low = std::max(0.0f, y_low - 0.03f);
    y_high = std::min(1.0f, y_high + 0.03f);
    if (y_high - y_low < 1e-3f) {
        y_high = y_low + 0.1f;
    }

    const auto to_screen = [&](const ic::AdvisorEntry& e) {
        const double x = std::log10(std::max(e.predict_ms_per_image, 1e-4));
        const float fx = static_cast<float>((x - x_low) / (x_high - x_low));
        const float fy = (e.accuracy - y_low) / (y_high - y_low);
        return ImVec2(plot_min.x + 6.0f + fx * (plot_max.x - plot_min.x - 12.0f),
                      plot_max.y - 6.0f - fy * (plot_max.y - plot_min.y - 12.0f));
    };

    const ImU32 text = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    char label[32];
    std::snprintf(label, sizeof(label), "%.0f%%", y_high * 100.0f);
    draw->AddText(ImVec2(origin.x, plot_min.y), text, label);
    std::snprintf(label, sizeof(label), "%.0f%%", y_low * 100.0f);
    draw->AddText(ImVec2(origin.x, plot_max.y - ImGui::GetTextLineHeight()), text, label);
    draw->AddText(ImVec2(plot_min.x, plot_max.y + 2.0f), text,
                  FormatMs(std::pow(10.0, x_low)).c_str());
    const std::string right = FormatMs(std::pow(10.0, x_high));
    draw->AddText(ImVec2(plot_max.x - ImGui::CalcTextSize(right.c_str()).x, plot_max.y + 2.0f),
                  text, right.c_str());

    const std::size_t pick =
        selected_ >= 0 ? static_cast<std::size_t>(selected_) : ranked.front().entry;
    int nearest = -1;
    float nearest_distance = 12.0f * 12.0f;
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    // Dominated points first, so the front is never hidden underneath them.
    for (const bool front_pass : {false, true}) {
        for (const ic::Recommendation& r : ranked) {
            if (r.pareto != front_pass) {
                continue;
            }
            const ImVec2 p = to_screen(entries[r.entry]);
            draw->AddCircleFilled(p, front_pass ? 5.0f : 4.0f,
                                  front_pass ? kFrontColour : kDominatedColour);
            if (r.entry == pick) {
                draw->AddCircle(p, 9.0f, kPickColour, 0, 2.0f);
            }
            const float dx = p.x - mouse.x;
            const float dy = p.y - mouse.y;
            if (hovered && dx * dx + dy * dy < nearest_distance) {
                nearest_distance = dx * dx + dy * dy;
                nearest = static_cast<int>(r.entry);
            }
        }
    }

    if (nearest >= 0) {
        const ic::AdvisorEntry& e = entries[static_cast<std::size_t>(nearest)];
        ImGui::SetTooltip("%s\n%.1f%%, %s per image", EntryName(e).c_str(), e.accuracy * 100.0f,
                          FormatMs(e.predict_ms_per_image).c_str());
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            selected_ = nearest;
        }
    }
}

void AdvisorPanel::DrawReasons(const std::vector<ic::Recommendation>& ranked) {
    const std::vector<ic::AdvisorEntry>& entries = Entries();
    const ic::Recommendation* chosen = &ranked.front();
    std::size_t rank = 0;
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        if (static_cast<int>(ranked[i].entry) == selected_) {
            chosen = &ranked[i];
            rank = i;
        }
    }
    const ic::AdvisorEntry& e = entries[chosen->entry];

    char heading[160];
    std::snprintf(heading, sizeof(heading), "#%zu  %s", rank + 1, EntryName(e).c_str());
    IconTextColoured(chosen->pareto ? Icon::kCheckCircle : Icon::kInfo,
                     chosen->pareto ? kGood : ImGui::GetStyle().Colors[ImGuiCol_Text], heading);
    for (const std::string& reason : chosen->reasons) {
        // Wrapped, so a long reason is not cut off at the panel's edge.
        ImGui::Bullet();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(reason.c_str());
        ImGui::PopTextWrapPos();
    }

    if (IconButton(Icon::kPlay, "Use this combination")) {
        training_.Select(e.feature_kind, e.classifier_kind);
    }
}

void AdvisorPanel::Draw() {
    session_entries_ = ic::AdvisorEntriesFromBenchmark(training_.BenchmarkRows());

    if (!ImGui::Begin(AppShell::kAdvisor)) {
        ImGui::End();
        return;
    }

    char session_label[64];
    std::snprintf(session_label, sizeof(session_label), "Last benchmark (%zu)",
                  session_entries_.size());
    if (ImGui::RadioButton(session_label, source_ == Source::kSession)) {
        source_ = Source::kSession;
        selected_ = -1;
    }
    ImGui::SameLine();
    if (!csv_name_.empty() && ImGui::RadioButton(csv_name_.c_str(), source_ == Source::kCsv)) {
        source_ = Source::kCsv;
        selected_ = -1;
    }
    ImGui::SameLine();
    if (IconSmallButton(Icon::kUpload, "Load CSV...")) {
        LoadCsv();
    }
    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kBad);
        IconText(Icon::kXCircle, error_.c_str());
        ImGui::PopStyleColor();
    }

    DrawWeights();
    ImGui::Separator();

    const std::vector<ic::AdvisorEntry>& entries = Entries();
    if (entries.empty()) {
        ImGui::TextDisabled("Run a benchmark, or load a benchmark CSV, to get advice.");
        ImGui::End();
        return;
    }
    if (selected_ >= static_cast<int>(entries.size())) {
        selected_ = -1;
    }

    const std::vector<ic::Recommendation> ranked = ic::Recommend(entries, weights_);

    // Side by side when there is room: docked in the default short bottom strip, the
    // plot stacked under the table had no height left at all.
    const ImVec2 available = ImGui::GetContentRegionAvail();
    if (available.x > 820.0f) {
        if (ImGui::BeginChild("advice_left", ImVec2(available.x * 0.6f, 0.0f))) {
            DrawTable(ranked);
            DrawReasons(ranked);
        }
        ImGui::EndChild();
        ImGui::SameLine();
        if (ImGui::BeginChild("advice_right", ImVec2(0.0f, 0.0f))) {
            DrawScatter(ranked);
        }
        ImGui::EndChild();
    } else {
        DrawTable(ranked);
        DrawReasons(ranked);
        ImGui::Separator();
        DrawScatter(ranked);
    }

    ImGui::End();
}

std::string AdvisorPanel::Summary() const {
    const std::vector<ic::AdvisorEntry>& entries = Entries();
    if (entries.empty()) {
        return {};
    }

    // Two separate lists, each labelled for what it is. A small local model given only
    // the weighted ranking answered "which is most accurate" from the top of that
    // ranking, which under a speed preset is nowhere near the most accurate entry.
    std::ostringstream out;
    out << "BENCHMARK (" << (source_ == Source::kCsv ? csv_name_ : "run in this session")
        << "), " << entries.size() << " combinations measured.\n";

    std::vector<std::size_t> by_accuracy(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        by_accuracy[i] = i;
    }
    std::stable_sort(by_accuracy.begin(), by_accuracy.end(), [&](std::size_t a, std::size_t b) {
        return entries[a].accuracy > entries[b].accuracy;
    });
    char line[200];

    // The conclusions are worked out here and stated outright. A 3B local model handed
    // the sorted table still named the second line as the most accurate; reading a
    // stated fact back is within its reach, picking the maximum out of a list was not.
    const auto extreme = [&](auto better) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < entries.size(); ++i) {
            if (better(entries[i], entries[best])) {
                best = i;
            }
        }
        return best;
    };
    const ic::AdvisorEntry& accurate = entries[by_accuracy.front()];
    const ic::AdvisorEntry& quickest = entries[extreme([](const auto& a, const auto& b) {
        return a.predict_ms_per_image < b.predict_ms_per_image;
    })];
    const ic::AdvisorEntry& cheapest = entries[extreme(
        [](const auto& a, const auto& b) { return a.fit_ms < b.fit_ms; })];
    const ic::AdvisorEntry& smallest = entries[extreme(
        [](const auto& a, const auto& b) { return a.model_kb < b.model_kb; })];
    std::snprintf(line, sizeof(line), "MOST ACCURATE: %s, %.1f%%.\n", EntryName(accurate).c_str(),
                  accurate.accuracy * 100.0f);
    out << line;
    std::snprintf(line, sizeof(line), "FASTEST TO CLASSIFY: %s, %s per image, %.1f%%.\n",
                  EntryName(quickest).c_str(), FormatMs(quickest.predict_ms_per_image).c_str(),
                  quickest.accuracy * 100.0f);
    out << line;
    std::snprintf(line, sizeof(line), "FASTEST TO TRAIN: %s, %s, %.1f%%.\n",
                  EntryName(cheapest).c_str(), FormatMs(cheapest.fit_ms).c_str(),
                  cheapest.accuracy * 100.0f);
    out << line;
    std::snprintf(line, sizeof(line), "SMALLEST MODEL: %s, %.1f KB, %.1f%%.\n",
                  EntryName(smallest).c_str(), smallest.model_kb, smallest.accuracy * 100.0f);
    out << line;

    // "Fast but still good" is what most practical questions come down to, and the
    // answer is a filter plus a minimum that the program can state exactly.
    const float floor = accurate.accuracy - 0.10f;
    std::size_t near_fast = by_accuracy.front();
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].accuracy >= floor &&
            entries[i].predict_ms_per_image < entries[near_fast].predict_ms_per_image) {
            near_fast = i;
        }
    }
    const ic::AdvisorEntry& compromise = entries[near_fast];
    std::snprintf(line, sizeof(line),
                  "FASTEST WITHIN 10 POINTS OF THE BEST: %s, %.1f%%, %s per image (%.1f points "
                  "below the most accurate).\n",
                  EntryName(compromise).c_str(), compromise.accuracy * 100.0f,
                  FormatMs(compromise.predict_ms_per_image).c_str(),
                  (accurate.accuracy - compromise.accuracy) * 100.0f);
    out << line;

    const std::vector<ic::Recommendation> balanced =
        ic::Recommend(entries, ic::AdvisorWeights{1.0f, 0.5f, 0.3f, 0.3f});
    std::snprintf(line, sizeof(line), "BEST BALANCE of accuracy, speed and size: %s, %.1f%%.\n",
                  EntryName(entries[balanced.front().entry]).c_str(),
                  entries[balanced.front().entry].accuracy * 100.0f);
    out << line;
    out << "Full table, sorted by accuracy, best first:\n";
    for (std::size_t i : by_accuracy) {
        const ic::AdvisorEntry& e = entries[i];
        std::snprintf(line, sizeof(line), "- %s: accuracy %.1f%%, %s per image, training %s\n",
                      EntryName(e).c_str(), e.accuracy * 100.0f,
                      FormatMs(e.predict_ms_per_image).c_str(), FormatMs(e.fit_ms).c_str());
        out << line;
    }

    std::snprintf(line, sizeof(line),
                  "ADVISOR RANKING for the user's current priorities (accuracy %.2f, prediction "
                  "speed %.2f, training speed %.2f, small model %.2f), top 3:\n",
                  weights_.accuracy, weights_.predict_speed, weights_.train_speed,
                  weights_.small_model);
    out << line;
    const std::vector<ic::Recommendation> ranked = ic::Recommend(entries, weights_);
    for (std::size_t i = 0; i < std::min<std::size_t>(ranked.size(), 3); ++i) {
        out << i + 1 << ". " << EntryName(entries[ranked[i].entry]) << ":";
        for (const std::string& reason : ranked[i].reasons) {
            out << " " << reason << ";";
        }
        out << "\n";
    }
    return out.str();
}

}  // namespace gui
