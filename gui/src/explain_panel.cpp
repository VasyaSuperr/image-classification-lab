#include "explain_panel.h"

#include "explain_widgets.h"

#include "app_shell.h"
#include "help.h"
#include "icons.h"

#include "ic/preprocess.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <numeric>
#include <random>
#include <unordered_set>

namespace gui {

// --- Shared drawing pieces ------------------------------------------------------------

namespace widgets {

void Heading(const char* text) {
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.6f);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
    ImGui::Spacing();
}

void Lead(const ic::Text& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text.Get(HelpLanguage()));
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
}

void Note(const ic::Text& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", text.Get(HelpLanguage()));
    ImGui::PopTextWrapPos();
}

void Fact(const char* label, const char* value, const ImVec4& colour) {
    ImGui::TextDisabled("%s", label);
    ImGui::SameLine();
    ImGui::TextColored(colour, "%s", value);
}

void Formula(const char* text) {
    // Large, but never wider than the panel: a long formula shrinks to fit.
    const ImVec2 padding(12.0f, 8.0f);
    const float base = ImGui::GetStyle().FontSizeBase;
    const float room = ImGui::GetContentRegionAvail().x - padding.x * 2.0f - 4.0f;
    const float natural = ImGui::CalcTextSize(text).x;  // at the base size
    const float scale = natural > 0.0f ? std::clamp(room / natural, 1.0f, 1.5f) : 1.5f;
    ImGui::PushFont(nullptr, base * scale);
    const ImVec2 size = ImGui::CalcTextSize(text);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 end(origin.x + size.x + padding.x * 2.0f, origin.y + size.y + padding.y * 2.0f);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg), 6.0f);
    draw->AddRect(origin, end, ImGui::GetColorU32(kAccent), 6.0f, 0, 1.5f);
    draw->AddText(ImVec2(origin.x + padding.x, origin.y + padding.y), ImGui::GetColorU32(ImGuiCol_Text), text);
    ImGui::Dummy(ImVec2(end.x - origin.x, end.y - origin.y));
    ImGui::PopFont();
    ImGui::Spacing();
}

void Big(const char* text, const ImVec4& colour) {
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.8f);
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    ImGui::PopFont();
}

ImVec2 Fit(const Texture& texture, float side) {
    if (!texture.Valid() || texture.Width() <= 0 || texture.Height() <= 0) {
        return ImVec2(side, side);
    }
    const float scale = std::min(side / static_cast<float>(texture.Width()),
                                 side / static_cast<float>(texture.Height()));
    return ImVec2(static_cast<float>(texture.Width()) * scale,
                  static_cast<float>(texture.Height()) * scale);
}

ImVec4 Picture(const char* id, const Texture& texture, const ic::Image& image, float side) {
    const ImVec2 size = Fit(texture, side);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, size);
    if (texture.Valid()) {
        ImGui::GetWindowDrawList()->AddImage(static_cast<ImTextureID>(texture.Id()), origin,
                                             ImVec2(origin.x + size.x, origin.y + size.y));
    }
    ImGui::GetWindowDrawList()->AddRect(origin, ImVec2(origin.x + size.x, origin.y + size.y),
                                        ImGui::GetColorU32(ImGuiCol_Border));
    if (ImGui::IsItemHovered() && !image.Empty()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        const int x = std::clamp(static_cast<int>((mouse.x - origin.x) / size.x * image.width), 0,
                                 image.width - 1);
        const int y = std::clamp(static_cast<int>((mouse.y - origin.y) / size.y * image.height),
                                 0, image.height - 1);
        const std::size_t at = (static_cast<std::size_t>(y) * image.width + x) *
                               static_cast<std::size_t>(image.channels);
        if (image.channels == 1) {
            ImGui::SetTooltip(L("dot %d, %d: brightness %d of 255 = %.3f", "крапка %d, %d: яскравість %d із 255 = %.3f"), x, y, image.pixels[at],
                              image.pixels[at] / 255.0);
        } else {
            ImGui::SetTooltip(L("dot %d, %d: red %d, green %d, blue %d", "крапка %d, %d: червоний %d, зелений %d, синій %d"), x, y, image.pixels[at],
                              image.pixels[at + 1], image.pixels[at + 2]);
        }
    }
    return ImVec4(origin.x, origin.y, size.x, size.y);
}

void Captioned(const char* id, const Texture& texture, const ic::Image& image, float side,
               const char* caption) {
    ImGui::BeginGroup();
    Picture(id, texture, image, side);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + side);
    ImGui::TextDisabled("%s", caption);
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
}

void NumberGrid(const char* id, const float* values, int columns, int rows, float cell,
                float low, float high, bool signed_colours, const char* format) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(cell * static_cast<float>(columns), cell * static_cast<float>(rows)));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float largest = std::max({std::abs(low), std::abs(high), 1e-6f});
    char text[256];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < columns; ++c) {
            const float value = values[r * columns + c];
            ImVec4 fill;
            float brightness = 0.0f;
            if (signed_colours) {
                const float t = std::clamp(value / largest, -1.0f, 1.0f);
                fill = t >= 0.0f ? ImVec4(1.0f, 1.0f - 0.65f * t, 1.0f - 0.7f * t, 1.0f)
                                 : ImVec4(1.0f + 0.7f * t, 1.0f + 0.5f * t, 1.0f, 1.0f);
                brightness = 0.8f;
            } else {
                brightness = high > low ? std::clamp((value - low) / (high - low), 0.0f, 1.0f) : 0.0f;
                fill = ImVec4(brightness, brightness, brightness, 1.0f);
            }
            const ImVec2 from(origin.x + c * cell, origin.y + r * cell);
            const ImVec2 to(from.x + cell, from.y + cell);
            draw->AddRectFilled(from, to, ImGui::GetColorU32(fill));
            draw->AddRect(from, to, IM_COL32(90, 100, 130, 160));
            std::snprintf(text, sizeof(text), format, value);
            const ImVec2 size = ImGui::CalcTextSize(text);
            if (size.x < cell - 2.0f) {
                draw->AddText(ImVec2(from.x + (cell - size.x) * 0.5f, from.y + (cell - size.y) * 0.5f),
                              brightness > 0.55f ? IM_COL32(20, 20, 30, 255) : IM_COL32(235, 235, 245, 255),
                              text);
            }
        }
    }
    if (ImGui::IsItemHovered()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        const int c = std::clamp(static_cast<int>((mouse.x - origin.x) / cell), 0, columns - 1);
        const int r = std::clamp(static_cast<int>((mouse.y - origin.y) / cell), 0, rows - 1);
        ImGui::SetTooltip("%.5f", values[r * columns + c]);
    }
}

void NextInRow(float width) {
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= right) {
        ImGui::SameLine();
    }
}

void ScoreBars(const ic::Prediction& prediction, const std::vector<std::string>& names,
               int true_label, std::size_t shown) {
    std::vector<std::size_t> order(prediction.scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return prediction.scores[a] > prediction.scores[b];
    });
    if (order.empty()) {
        return;
    }
    const float highest = prediction.scores[order.front()];
    const float lowest = prediction.scores[order.back()];
    const float span = highest - lowest;

    if (!ImGui::BeginTable("scores", 3, ImGuiTableFlags_SizingStretchProp)) {
        return;
    }
    ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, 120.0f);
    ImGui::TableSetupColumn("bar");
    ImGui::TableSetupColumn(L("value", "значення"), ImGuiTableColumnFlags_WidthFixed, 70.0f);
    for (std::size_t i = 0; i < std::min(order.size(), shown); ++i) {
        const std::size_t index = order[i];
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        const char* name = index < names.size() ? names[index].c_str() : "?";
        if (static_cast<int>(index) == true_label) {
            ImGui::TextColored(kGood, "%s (true)", name);
        } else {
            ImGui::TextUnformatted(name);
        }
        ImGui::TableSetColumnIndex(1);
        if (i == 0) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, kGood);
        }
        ImGui::ProgressBar(span > 0.0f ? (prediction.scores[index] - lowest) / span : 1.0f,
                           ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.7f), "");
        if (i == 0) {
            ImGui::PopStyleColor();
        }
        ImGui::TableSetColumnIndex(2);
        ImGui::TextDisabled("%.3f", prediction.scores[index]);
    }
    ImGui::EndTable();
}

namespace {
bool g_plain_hidden = false;
}  // namespace

void HidePlain(bool hidden) {
    g_plain_hidden = hidden;
}

void Plain(const ic::Text& text) {
    if (g_plain_hidden) {
        return;
    }
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.45f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 8.0f));
    ImGui::PushID(&text);
    if (ImGui::BeginChild("plain", ImVec2(-1.0f, 0.0f),
                          ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding)) {
        ImGui::TextColored(kAccent, "%s", L("In plain words", "Простими словами"));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(text.Get(HelpLanguage()));
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();
    ImGui::PopID();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::Spacing();
}

void Section(const char* title) {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, kAccent);
    ImGui::PushStyleVar(ImGuiStyleVar_SeparatorTextBorderSize, 2.0f);
    ImGui::SeparatorText(title);
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void Symbols(const char* id, const std::vector<Symbol>& rows) {
    const bool values = std::any_of(rows.begin(), rows.end(), [](const Symbol& row) { return !row.value.empty(); });
    if (!ImGui::BeginTable(id, values ? 3 : 2,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) {
        return;
    }
    ImGui::TableSetupColumn(L("symbol", "позначення"), ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn(L("what it is", "що це"), ImGuiTableColumnFlags_WidthStretch);
    if (values) {
        ImGui::TableSetupColumn(L("here", "тут"), ImGuiTableColumnFlags_WidthFixed);
    }
    ImGui::TableHeadersRow();
    for (const Symbol& row : rows) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(kAccent, "%s", row.symbol.c_str());
        ImGui::TableSetColumnIndex(1);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(row.meaning.c_str());
        ImGui::PopTextWrapPos();
        if (values) {
            ImGui::TableSetColumnIndex(2);
            ImGui::TextUnformatted(row.value.c_str());
        }
    }
    ImGui::EndTable();
}

void Verdict(bool agrees, const char* text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(agrees ? kGood : kWarn, "%s %s", agrees ? "\u221a" : "!", text);
    ImGui::PopTextWrapPos();
}

std::string Bracketed(float value, const char* format) {
    char text[64];
    std::snprintf(text, sizeof(text), format, value);
    return value < 0.0f ? "(" + std::string(text) + ")" : std::string(text);
}

std::string Format(const char* format, ...) {
    char text[512];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(text, sizeof(text), format, arguments);
    va_end(arguments);
    return text;
}

ImU32 ClassColour(int label) {
    static const ImU32 kColours[] = {
        IM_COL32(239, 83, 80, 255),  IM_COL32(66, 165, 245, 255), IM_COL32(102, 187, 106, 255),
        IM_COL32(255, 202, 40, 255), IM_COL32(171, 71, 188, 255), IM_COL32(38, 198, 218, 255),
        IM_COL32(255, 112, 67, 255), IM_COL32(141, 110, 99, 255), IM_COL32(236, 64, 122, 255),
        IM_COL32(156, 204, 101, 255)};
    return kColours[static_cast<std::size_t>(std::max(0, label)) % std::size(kColours)];
}

void ClassStrip(const char* id, const std::vector<float>& shares, const std::vector<std::string>& names,
                float width, float height) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    float total = 0.0f;
    for (float share : shares) {
        total += std::max(0.0f, share);
    }
    float left = origin.x;
    for (std::size_t c = 0; c < shares.size(); ++c) {
        const float part = total > 0.0f ? std::max(0.0f, shares[c]) / total * width : 0.0f;
        if (part <= 0.0f) {
            continue;
        }
        const ImVec2 from(left, origin.y);
        const ImVec2 to(left + part, origin.y + height);
        draw->AddRectFilled(from, to, ClassColour(static_cast<int>(c)));
        draw->AddLine(ImVec2(to.x, from.y), to, IM_COL32(20, 20, 30, 255));
        const char* name = c < names.size() ? names[c].c_str() : "?";
        if (part > ImGui::CalcTextSize(name).x + 6.0f) {
            draw->AddText(ImVec2(from.x + 3.0f, from.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                          IM_COL32(20, 20, 30, 255), name);
        }
        if (hovered && ImGui::IsMouseHoveringRect(from, to)) {
            ImGui::SetTooltip("%s: %.1f%%", name, std::max(0.0f, shares[c]) / std::max(total, 1e-9f) * 100.0f);
        }
        left += part;
    }
    draw->AddRect(origin, ImVec2(origin.x + width, origin.y + height), ImGui::GetColorU32(ImGuiCol_Border));
}

bool ClassButtons(const char* id, const std::vector<std::string>& names, int* selected, int answer) {
    bool picked = false;
    ImGui::PushID(id);
    for (std::size_t c = 0; c < names.size(); ++c) {
        std::string label = names[c];
        if (static_cast<int>(c) == answer) {
            label += " *";
        }
        if (c > 0) {
            NextInRow(ImGui::CalcTextSize(label.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f);
        }
        const bool on = static_cast<int>(c) == *selected;
        ImGui::PushID(static_cast<int>(c));
        if (on) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
        }
        if (ImGui::Button(label.c_str())) {
            *selected = static_cast<int>(c);
            picked = true;
        }
        if (on) {
            ImGui::PopStyleColor();
        }
        ImGui::PopID();
    }
    ImGui::PopID();
    return picked;
}

void Headline(const char* text) {
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.35f);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::PopFont();
    ImGui::Spacing();
    ImGui::Spacing();
}

ImVec4 TextColour() {
    return ImGui::GetStyleColorVec4(ImGuiCol_Text);
}

void WordFormula(const std::vector<Chunk>& chunks) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.07f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.35f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 10.0f));
    ImGui::PushID(&chunks);
    if (ImGui::BeginChild("word_formula", ImVec2(-1.0f, 0.0f),
                          ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding)) {
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, ImGui::GetStyle().ItemSpacing.y));
        const float right = ImGui::GetContentRegionAvail().x;
        float used = 0.0f;
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const float width = ImGui::CalcTextSize(chunks[i].text.c_str()).x;
            if (i > 0 && used + width <= right) {
                ImGui::SameLine();
            } else if (i > 0) {
                used = 0.0f;
            }
            ImGui::TextColored(chunks[i].colour, "%s", chunks[i].text.c_str());
            used += width;
        }
        ImGui::PopStyleVar();
        ImGui::PopFont();
    }
    ImGui::EndChild();
    ImGui::PopID();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::Spacing();
}

void Meter(const char* id, float share, const char* left_label, const char* right_label, const ImVec4& colour, float width) {
    share = std::clamp(share, 0.0f, 1.0f);
    const float height = 14.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float labels = ImGui::GetTextLineHeight();
    ImGui::InvisibleButton(id, ImVec2(width, height + labels + 10.0f));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 end(origin.x + width, origin.y + height);
    draw->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg), height * 0.5f);
    draw->AddRectFilled(origin, ImVec2(origin.x + std::max(height, width * share), end.y), ImGui::GetColorU32(colour), height * 0.5f);
    const float at = origin.x + width * share;
    draw->AddCircleFilled(ImVec2(std::clamp(at, origin.x + height * 0.5f, end.x - height * 0.5f), origin.y + height * 0.5f), height * 0.75f,
                          IM_COL32(255, 255, 255, 255));
    draw->AddText(ImVec2(origin.x, end.y + 4.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), left_label);
    draw->AddText(ImVec2(end.x - ImGui::CalcTextSize(right_label).x, end.y + 4.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), right_label);
}

void Card(const char* id, const Texture& texture, const ic::Image& image, float side, const char* caption,
          const ImVec4& caption_colour, const char* note, bool framed) {
    ImGui::BeginGroup();
    const ImVec4 box = Picture(id, texture, image, side);
    if (framed) {
        ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 3.0f, box.y - 3.0f), ImVec2(box.x + box.z + 3.0f, box.y + box.w + 3.0f),
                                            ImGui::GetColorU32(caption_colour), 4.0f, 0, 3.0f);
    }
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
    const float width = ImGui::CalcTextSize(caption).x;
    if (width < box.z) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (box.z - width) * 0.5f);
    }
    ImGui::TextColored(caption_colour, "%s", caption);
    ImGui::PopFont();
    if (note != nullptr) {
        const float note_width = ImGui::CalcTextSize(note).x;
        if (note_width < box.z) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (box.z - note_width) * 0.5f);
        }
        ImGui::TextDisabled("%s", note);
    }
    ImGui::EndGroup();
}

void Arrow(float side, float gap) {
    ImGui::SameLine(0.0f, gap);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, side * 0.38f));
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 2.0f);
    ImGui::TextColored(ImVec4(0.70f, 0.72f, 0.80f, 1.0f), "->");
    ImGui::PopFont();
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, gap);
}

void Caption(const char* text, const ImVec4& colour) {
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.15f);
    ImGui::TextColored(colour, "%s", text);
    ImGui::PopFont();
}

bool Details(const char* id) {
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.12f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.22f));
    const std::string label = std::string(L("Show the formula and the exact numbers", "Показати формулу й точні числа")) + "##" + id;
    const bool open = ImGui::CollapsingHeader(label.c_str());
    ImGui::PopStyleColor(2);
    return open;
}

}  // namespace widgets

using namespace widgets;

namespace {

constexpr float kLarge = 240.0f;
constexpr int kPatch = 8;

// Titles of the steps every model shares.
const ic::Text kTitleImage = {"The image", "Зображення"};
const ic::Text kTitlePrepare = {"Preparation", "Підготовка"};
const ic::Text kTitleNumbers = {"The image as numbers", "Зображення як числа"};
const ic::Text kTitleRaw = {"Features: raw pixels", "Ознаки: сирі пікселі"};
const ic::Text kTitleHogEdges = {"HOG 1: finding edges", "HOG 1: шукаємо краї"};
const ic::Text kTitleHogCells = {"HOG 2: directions per square", "HOG 2: напрямки в квадратах"};
const ic::Text kTitleHogBlocks = {"HOG 3: evening out", "HOG 3: вирівнювання"};
const ic::Text kTitleHistogramPixel = {"Histogram 1: a pixel into a range", "Гістограма 1: піксель у діапазон"};
const ic::Text kTitleHistogramCount = {"Histogram 2: counting", "Гістограма 2: підрахунок"};
const ic::Text kTitleHistogramLost = {"Histogram 3: what is lost", "Гістограма 3: що втрачається"};
const ic::Text kTitlePcaLearned = {"PCA 1: the patterns", "PCA 1: шаблони"};
const ic::Text kTitlePcaAmount = {"PCA 2: 32 numbers", "PCA 2: 32 числа"};
const ic::Text kTitlePcaRebuild = {"PCA 3: building it back", "PCA 3: збирання назад"};
const ic::Text kTitleVector = {"What the classifier receives", "Що отримує класифікатор"};
const ic::Text kTitleNoModel = {"No model yet", "Моделі ще немає"};

const ic::Text kImageText = {
    "This is the image we follow through the model. Every next step shows what is done to "
    "it, with the real numbers of this image.",
    "Це зображення, яке ми проведемо крізь модель. Кожен наступний крок показує, що з ним "
    "роблять, на справжніх числах саме цього зображення."};
const ic::Text kPrepareText = {
    "Every image is brought to the same form the model was trained on: the same size and, "
    "if so trained, grey. A model compares numbers position by position, so every image must "
    "have exactly the same number of them.",
    "Кожне зображення приводиться до того самого вигляду, на якому вчилась модель: той самий "
    "розмір і, якщо так навчалась, сірий колір. Модель порівнює числа позиція за позицією, "
    "тож у кожного зображення їх має бути однаково."};
const ic::Text kRawText = {
    "With raw pixels nothing more is computed: the rows of the table are laid one after "
    "another into one long list, and that list is the features. The classifier must find "
    "the shape in it by itself.",
    "Для сирих пікселів більше нічого не обчислюється: рядки таблиці стають один за одним у "
    "довгий список, і цей список - це ознаки. Форму в ньому класифікатор мусить знайти сам."};
const ic::Text kVectorText = {
    "Whatever the method, the classifier receives only a list of numbers. Below are the "
    "largest of them and where each comes from.",
    "Хоч яким був метод, класифікатор отримує лише список чисел. Нижче - найбільші з них і "
    "звідки кожне взялося."};
const ic::Text kNoModelText = {
    "To see how a model decides, train one (Run in the toolbar) or load a saved one in the "
    "Models panel. The steps above already show how the image turns into features.",
    "Щоб побачити, як модель вирішує, навчіть її (Run на панелі інструментів) або завантажте "
    "збережену в панелі Models. Кроки вище вже показують, як зображення стає ознаками."};

}  // namespace

ExplainPanel::ExplainPanel(const DatasetPanel& dataset_panel, const TrainingPanel& training_panel,
                           const ActiveModel& active_model, const ImagePanel& image_panel)
    : dataset_(dataset_panel),
      training_(training_panel),
      active_(active_model),
      image_panel_(image_panel) {}

bool ExplainPanel::ModelIsFromLastRun() const {
    return active_.Ready() && training_.HasResult() &&
           training_.LastResult().model == active_.Model();
}

bool ExplainPanel::ClassesMatchDataset() const {
    return !active_.Ready() || active_.ClassNames() == dataset_.GetDataset().class_names;
}

void ExplainPanel::BuildTrainingRows() {
    const ic::Dataset& dataset = dataset_.GetDataset();
    const void* model = active_.Model().get();
    const std::size_t columns = features_.size();
    if (!extractor_ || columns == 0 ||
        (train_rows_model_ == model && train_rows_dataset_ == dataset.samples.data())) {
        return;
    }
    // Past these sizes only every n-th row is kept, so a large colour dataset does not
    // take hundreds of megabytes.
    constexpr std::size_t kMaxRows = 6000;
    constexpr std::size_t kMaxValues = 8'000'000;
    train_rows_model_ = model;
    train_rows_dataset_ = dataset.samples.data();
    train_features_.clear();
    train_labels_.clear();
    train_spread_.clear();
    train_class_rows_.assign(active_.ClassNames().size(), 0);
    train_rows_trained_ = ModelIsFromLastRun();
    if (!ClassesMatchDataset()) {
        return;  // pictures of other classes are nothing to compare this model's answer with
    }
    std::vector<std::size_t> rows;
    if (train_rows_trained_) {
        rows = training_.LastResult().model_train_rows;
    } else {
        rows.resize(dataset.samples.size());
        std::iota(rows.begin(), rows.end(), std::size_t{0});
    }
    std::erase_if(rows, [&](std::size_t row) { return row >= dataset.samples.size(); });
    for (std::size_t row : rows) {
        const int label = dataset.samples[row].label;
        if (label >= 0 && static_cast<std::size_t>(label) < train_class_rows_.size()) {
            ++train_class_rows_[static_cast<std::size_t>(label)];
        }
    }
    const std::size_t limit = std::max<std::size_t>(1, std::min(kMaxRows, kMaxValues / columns));
    const std::size_t step = std::max<std::size_t>(1, (rows.size() + limit - 1) / limit);
    train_rows_sampled_ = step > 1;
    for (std::size_t r = 0; r < rows.size(); r += step) {
        const ic::Sample& sample = dataset.samples[rows[r]];
        const std::vector<float> row = extractor_->Transform(ic::ApplyPreprocess(sample.image, spec_));
        if (row.size() != columns) {
            train_features_.clear();
            train_labels_.clear();
            return;
        }
        train_features_.insert(train_features_.end(), row.begin(), row.end());
        train_labels_.push_back(sample.label);
    }
    train_spread_.assign(columns, 0.0f);
    const std::size_t count = train_labels_.size();
    for (std::size_t c = 0; c < columns && count > 0; ++c) {
        double sum = 0.0;
        double squares = 0.0;
        for (std::size_t r = 0; r < count; ++r) {
            const double value = train_features_[r * columns + c];
            sum += value;
            squares += value * value;
        }
        const double mean = sum / static_cast<double>(count);
        train_spread_[c] = static_cast<float>(std::sqrt(std::max(0.0, squares / static_cast<double>(count) - mean * mean)));
    }
}

std::optional<std::size_t> ExplainPanel::FeatureAt(int x, int y, const std::vector<float>& importance) const {
    if (!kind_) {
        return std::nullopt;
    }
    std::optional<std::size_t> best;
    for (std::size_t f = 0; f < importance.size(); ++f) {
        const std::optional<ic::PixelBox> where = ic::FeatureLocation(*kind_, f, spec_);
        if (where && x >= where->x && x < where->x + where->width && y >= where->y && y < where->y + where->height &&
            (!best || std::abs(importance[f]) > std::abs(importance[*best]))) {
            best = f;
        }
    }
    return best;
}

void ExplainPanel::FeaturePicker(const char* id, const Texture& texture, const ic::Image& image, float side,
                                 const std::vector<float>& importance, std::size_t* feature) {
    const ImVec4 box = Picture(id, texture, image, side);
    if (!kind_ || spec_.size <= 0) {
        return;
    }
    const float pixel = box.z / static_cast<float>(spec_.size);
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        if (const std::optional<std::size_t> picked =
                FeatureAt(std::clamp(static_cast<int>((mouse.x - box.x) / pixel), 0, spec_.size - 1),
                          std::clamp(static_cast<int>((mouse.y - box.y) / pixel), 0, spec_.size - 1), importance)) {
            *feature = *picked;
        }
    }
    if (const std::optional<ic::PixelBox> where = ic::FeatureLocation(*kind_, *feature, spec_)) {
        // A single pixel gets a frame a little wider than itself, or it is lost on a
        // small picture.
        const float grow = where->width == 1 ? std::max(2.0f, pixel * 0.5f) : 0.0f;
        ImGui::GetWindowDrawList()->AddRect(
            ImVec2(box.x + static_cast<float>(where->x) * pixel - grow, box.y + static_cast<float>(where->y) * pixel - grow),
            ImVec2(box.x + static_cast<float>(where->x + where->width) * pixel + grow,
                   box.y + static_cast<float>(where->y + where->height) * pixel + grow),
            IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);
    }
}

ic::PreprocessSpec ExplainPanel::CurrentSpec() const {
    return active_.Ready() ? active_.Preprocess() : dataset_.Spec();
}

const char* ExplainPanel::ClassName(int label) const {
    const std::vector<std::string>& names =
        active_.Ready() ? active_.ClassNames() : dataset_.GetDataset().class_names;
    return label >= 0 && static_cast<std::size_t>(label) < names.size()
               ? names[static_cast<std::size_t>(label)].c_str()
               : "?";
}

std::vector<std::size_t> ExplainPanel::Candidates(bool* held_out) const {
    const std::size_t count = dataset_.GetDataset().samples.size();
    std::vector<std::size_t> rows;
    if (ModelIsFromLastRun()) {
        *held_out = true;
        const ic::ExperimentResult& result = training_.LastResult();
        if (!mistakes_only_) {
            rows = result.model_test_rows;
        } else {
            // Mistakes are collected over every fold, but only those of the last fold
            // were made by the model kept; the rest it may well have trained on.
            const std::unordered_set<std::size_t> held(result.model_test_rows.begin(),
                                                       result.model_test_rows.end());
            for (const ic::Misclassification& mistake : result.mistakes) {
                if (held.count(mistake.sample_index) > 0) {
                    rows.push_back(mistake.sample_index);
                }
            }
        }
        rows.erase(std::remove_if(rows.begin(), rows.end(),
                                  [count](std::size_t row) { return row >= count; }),
                   rows.end());
        return rows;
    }
    *held_out = false;
    rows.resize(count);
    std::iota(rows.begin(), rows.end(), std::size_t{0});
    return rows;
}

void ExplainPanel::Refresh() {
    // A picture just opened in the Image panel is what the user wants analysed.
    if (image_panel_.Version() != seen_image_version_) {
        seen_image_version_ = image_panel_.Version();
        if (!image_panel_.CurrentImage().Empty()) {
            source_ = Source::kLoaded;
        }
    }

    const ic::Dataset& dataset = dataset_.GetDataset();
    const int feature = active_.Ready() ? -2 : static_cast<int>(training_.Spec().feature_kind);
    bool held_out = false;
    const std::vector<std::size_t> rows =
        source_ == Source::kHeldOut ? Candidates(&held_out) : std::vector<std::size_t>{};
    if (!rows.empty()) {
        position_ %= rows.size();
    }
    const std::size_t row = rows.empty() ? static_cast<std::size_t>(-1) : rows[position_];

    const bool changed = built_model_ != active_.Model().get() ||
                         built_dataset_ != static_cast<const void*>(dataset.samples.data()) ||
                         built_source_ != source_ || built_mistakes_only_ != mistakes_only_ ||
                         built_feature_ != feature ||
                         (source_ == Source::kHeldOut && built_row_ != row) ||
                         (source_ == Source::kLoaded && built_version_ != image_panel_.Version());
    if (!changed) {
        return;
    }
    built_model_ = active_.Model().get();
    built_dataset_ = dataset.samples.data();
    built_source_ = source_;
    built_mistakes_only_ = mistakes_only_;
    built_feature_ = feature;
    built_row_ = row;
    built_version_ = image_panel_.Version();

    has_image_ = false;
    if (source_ == Source::kLoaded) {
        if (image_panel_.CurrentImage().Empty()) {
            pages_.clear();
            return;
        }
        input_ = image_panel_.CurrentImage();
        true_label_ = -1;
        held_out_ = false;
        image_name_ = L("your image (Image panel)", "ваше зображення (панель Image)");
    } else {
        if (rows.empty()) {
            pages_.clear();
            return;
        }
        row_ = row;
        input_ = dataset.samples[row].image;
        // A label of another dataset's class list would be compared with the wrong names.
        true_label_ = ClassesMatchDataset() ? dataset.samples[row].label : -1;
        held_out_ = held_out;
        char name[256];
        std::snprintf(name, sizeof(name), L("test image, row %zu of %s", "тестове зображення, рядок %zu з %s"), row,
                      dataset_.DatasetName().c_str());
        image_name_ = name;
    }
    Rebuild();
}

void ExplainPanel::Rebuild() {
    ++image_serial_;
    raw_row_ = -1;
    spec_ = CurrentSpec();
    prepared_ = ic::ApplyPreprocess(input_, spec_);
    input_texture_.Upload(input_);
    prepared_texture_.Upload(prepared_);

    // The active model's own extractor when there is one: a PCA basis exists only as
    // learned by a model. Without a model the stateless representations can still be
    // shown, built the way a run would build them.
    extractor_.reset();
    if (active_.Ready()) {
        extractor_ = active_.Extractor();
    } else if (training_.Spec().feature_kind != ic::FeatureKind::kPca) {
        extractor_ = ic::MakeExtractor(training_.Spec().feature_kind, spec_);
    }
    kind_ = extractor_ ? ic::KindOfExtractor(*extractor_)
                       : std::optional<ic::FeatureKind>(ic::FeatureKind::kPca);
    features_ = extractor_ ? extractor_->Transform(prepared_) : std::vector<float>{};

    has_prediction_ = false;
    if (active_.Ready()) {
        prediction_ = active_.Classify(input_);
        has_prediction_ = !prediction_.scores.empty();
    }

    // The 8x8 window shown as numbers is put where the image changes most: on the edge
    // of the shape, so it holds dark and bright pixels both. Inside a stroke or on the
    // background every number would be the same and the table would teach nothing.
    {
        const ic::Image grey = ic::ToGrayscale(prepared_);
        const int window = std::min(kPatch, std::max(1, std::min(grey.width, grey.height)));
        const auto at = [&grey](int x, int y) {
            return static_cast<float>(grey.pixels[static_cast<std::size_t>(y) * grey.width + x]);
        };
        float best = -1.0f;
        patch_x_ = 0;
        patch_y_ = 0;
        for (int y0 = 0; y0 + window <= grey.height; ++y0) {
            for (int x0 = 0; x0 + window <= grey.width; ++x0) {
                float change = 0.0f;
                for (int y = y0; y < y0 + window; ++y) {
                    for (int x = x0; x + 1 < x0 + window; ++x) {
                        change += std::abs(at(x + 1, y) - at(x, y));
                    }
                }
                for (int y = y0; y + 1 < y0 + window; ++y) {
                    for (int x = x0; x < x0 + window; ++x) {
                        change += std::abs(at(x, y + 1) - at(x, y));
                    }
                }
                if (change > best) {
                    best = change;
                    patch_x_ = x0;
                    patch_y_ = y0;
                }
            }
        }
    }

    if (kind_ == ic::FeatureKind::kHog) {
        BuildHog();
    }
    if (kind_ == ic::FeatureKind::kColorHistogram) {
        BuildHistogram();
    }

    BuildPca();

    BuildDecision();
    BuildNetwork();
    has_image_ = true;
    BuildPages();
}

// --- Navigation ------------------------------------------------------------------------

void ExplainPanel::DrawSource() {
    int source = static_cast<int>(source_);
    ImGui::RadioButton(L("Image panel", "Ваше зображення"), &source, static_cast<int>(Source::kLoaded));
    ImGui::SameLine();
    ImGui::RadioButton(L("Test image", "Тестове зображення"), &source, static_cast<int>(Source::kHeldOut));
    source_ = static_cast<Source>(source);

    if (source_ == Source::kHeldOut) {
        bool held_out = false;
        const std::vector<std::size_t> rows = Candidates(&held_out);
        if (!rows.empty()) {
            ImGui::SameLine(0.0f, 16.0f);
            if (ImGui::SmallButton("<")) {
                position_ = (position_ + rows.size() - 1) % rows.size();
            }
            ImGui::SameLine();
            ImGui::Text("%zu / %zu", position_ % rows.size() + 1, rows.size());
            ImGui::SameLine();
            if (ImGui::SmallButton(">")) {
                position_ = (position_ + 1) % rows.size();
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(L("Random", "Випадкове"))) {
                static std::mt19937 rng(std::random_device{}());
                position_ = std::uniform_int_distribution<std::size_t>(0, rows.size() - 1)(rng);
            }
        }
        ImGui::SameLine();
        ImGui::Checkbox(L("Mistakes only", "Лише помилки"), &mistakes_only_);
    }
    ImGui::SameLine(0.0f, 16.0f);
    DrawLanguageSwitch();

    if (!ClassesMatchDataset()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kWarn, "%s",
                           L("This model was trained on other classes than the open dataset has, so its answers "
                             "cannot be checked on these images. Open the dataset it was trained on.",
                             "Цю модель навчено на інших класах, ніж у відкритому наборі, тож її відповіді на цих "
                             "зображеннях не перевірити. Відкрийте набір, на якому її навчали."));
        ImGui::PopTextWrapPos();
    } else if (source_ == Source::kHeldOut && active_.Ready() && !ModelIsFromLastRun()) {
        ImGui::TextColored(kWarn, "%s",
                           L("This model was not trained in this session: these images may include ones "
                             "it learned from.",
                             "Цю модель навчено не в цьому сеансі: серед цих зображень можуть бути ті, на "
                             "яких вона вчилась."));
    }
}

void ExplainPanel::BuildPages() {
    const int previous = page_;
    pages_.clear();
    pages_.push_back({kTitleImage, [this] { PageImageSimple(); }});
    pages_.push_back({kTitlePrepare, [this] { PagePreparationSimple(); }});
    pages_.push_back({kTitleNumbers, [this] { PageNumbers(); }});

    const bool cnn = active_.Ready() &&
                     dynamic_cast<const ic::CnnClassifier*>(active_.Model().get()) != nullptr;
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kRawPixels:
            pages_.push_back({kTitleRaw, [this] { PageRawSimple(); }});
            break;
        case ic::FeatureKind::kHog:
            pages_.push_back({kTitleHogEdges, [this] { PageHogSimpleEdges(); }});
            pages_.push_back({kTitleHogCells, [this] { PageHogSimpleCells(); }});
            pages_.push_back({kTitleHogBlocks, [this] { PageHogSimpleBlocks(); }});
            break;
        case ic::FeatureKind::kColorHistogram:
            pages_.push_back({kTitleHistogramPixel, [this] { PageHistogramPixelSimple(); }});
            pages_.push_back({kTitleHistogramCount, [this] { PageHistogramCountSimple(); }});
            pages_.push_back({kTitleHistogramLost, [this] { PageHistogramLostSimple(); }});
            break;
        case ic::FeatureKind::kPca:
            pages_.push_back({kTitlePcaLearned, [this] { PagePcaSimplePatterns(); }});
            pages_.push_back({kTitlePcaAmount, [this] { PagePcaSimpleAmounts(); }});
            pages_.push_back({kTitlePcaRebuild, [this] { PagePcaSimpleRebuild(); }});
            break;
    }
    if (!cnn) {
        if (kind_ == ic::FeatureKind::kHog) {
            pages_.push_back({kTitleVector, [this] { PageHogSimpleVector(); }});
        } else {
            pages_.push_back({kTitleVector, [this] { PageVectorSimple(); }});
        }
    }

    if (!has_prediction_) {
        pages_.push_back({kTitleNoModel, [this] { PageNoModel(); }});
        page_ = std::clamp(previous, 0, static_cast<int>(pages_.size()) - 1);
        return;
    }

    const ic::Classifier* model = active_.Model().get();
    if (dynamic_cast<const ic::KnnClassifier*>(model) != nullptr) {
        pages_.push_back({{"k-NN 1: comparing", "k-NN 1: порівняння"}, [this] { PageKnnDistance(); }});
        pages_.push_back({{"k-NN 2: the most alike", "k-NN 2: найсхожіші"}, [this] { PageKnnNeighbours(); }});
        pages_.push_back({{"k-NN 3: the vote", "k-NN 3: голосування"}, [this] { PageKnnVote(); }});
    } else if (dynamic_cast<const ic::NearestCentroidClassifier*>(model) != nullptr) {
        pages_.push_back({{"Centroid 1: class averages", "Центроїд 1: середні класів"},
                          [this] { PageCentroidsSimple(); }});
        pages_.push_back({{"Centroid 2: distance to an average", "Центроїд 2: відстань до середнього"},
                          [this] { PageCentroidCompareSimple(); }});
        pages_.push_back({{"Centroid 3: nearest average", "Центроїд 3: найближче середнє"},
                          [this] { PageCentroidNearestSimple(); }});
    } else if (dynamic_cast<const ic::NaiveBayesClassifier*>(model) != nullptr) {
        pages_.push_back({{"Bayes 1: what it learned", "Баєс 1: що вивчив"}, [this] { PageBayesLearnedSimple(); }});
        pages_.push_back({{"Bayes 2: one number's term", "Баєс 2: доданок одного числа"},
                          [this] { PageBayesTermSimple(); }});
        pages_.push_back({{"Bayes 3: evidence of all numbers", "Баєс 3: докази всіх чисел"},
                          [this] { PageBayesEvidenceSimple(); }});
        pages_.push_back({{"Bayes 4: scores", "Баєс 4: бали"}, [this] { PageBayesScoresSimple(); }});
    } else if (const auto* tree = dynamic_cast<const ic::DecisionTreeClassifier*>(model)) {
        // One page per question the tree asked, so the path is walked like the tree walks
        // it. The titles need storage that outlives this call.
        static std::vector<std::string> titles;
        titles.resize(path_.size() * 2);
        for (std::size_t i = 0; i + 1 < path_.size(); ++i) {
            titles[i * 2] = "Question " + std::to_string(i + 1);
            titles[i * 2 + 1] = "Запитання " + std::to_string(i + 1);
        }
        pages_.push_back({{"Tree: the path", "Дерево: шлях"}, [this, tree] { PageTreePathSimple(*tree); }});
        tree_first_page_ = static_cast<int>(pages_.size());
        for (std::size_t i = 0; i + 1 < path_.size(); ++i) {
            pages_.push_back({{titles[i * 2].c_str(), titles[i * 2 + 1].c_str()}, [this, i, tree] { PageTreeQuestionSimple(i, *tree); }});
        }
        pages_.push_back({{"Leaf", "Листок"}, [this, tree] { PageTreeLeafSimple(*tree); }});
    } else if (dynamic_cast<const ic::RandomForestClassifier*>(model) != nullptr) {
        pages_.push_back({{"Forest 1: the votes", "Ліс 1: голоси"}, [this] { PageForestVotesSimple(); }});
        pages_.push_back({{"Forest 2: one tree", "Ліс 2: одне дерево"}, [this] { PageForestTreeSimple(); }});
        pages_.push_back({{"Forest 3: the average", "Ліс 3: середнє"}, [this] { PageForestAverageSimple(); }});
    } else if (dynamic_cast<const ic::MlpClassifier*>(model) != nullptr) {
        pages_.push_back({{"MLP 1: the network", "MLP 1: будова"}, [this] { PageMlpShapeSimple(); }});
        pages_.push_back({{"MLP 2: one neuron", "MLP 2: один нейрон"}, [this] { PageMlpNeuronSimple(); }});
        pages_.push_back({{"MLP 3: output", "MLP 3: вихід"}, [this] { PageMlpOutputSimple(); }});
        pages_.push_back({{"MLP 4: probabilities", "MLP 4: ймовірності"}, [this] { PageMlpProbabilitiesSimple(); }});
    } else if (cnn) {
        pages_.push_back({{"CNN 1: the network", "CNN 1: будова"}, [this] { PageCnnShapeSimple(); }});
        pages_.push_back({{"CNN 2: one filter", "CNN 2: один фільтр"}, [this] { PageCnnFilterSimple(); }});
        pages_.push_back({{"CNN 3: layer 1 maps", "CNN 3: карти шару 1"}, [this] { PageCnnFirstMapsSimple(); }});
        pages_.push_back({{"CNN 4: pooling", "CNN 4: зменшення"}, [this] { PageCnnPoolingSimple(); }});
        pages_.push_back({{"CNN 5: layer 2 maps", "CNN 5: карти шару 2"}, [this] { PageCnnSecondMapsSimple(); }});
        pages_.push_back({{"CNN 6: decision", "CNN 6: рішення"}, [this] { PageCnnDenseSimple(); }});
        pages_.push_back({{"CNN 7: probabilities", "CNN 7: ймовірності"}, [this] { PageCnnProbabilitiesSimple(); }});
    } else {
        // Softmax regression and the linear SVM.
        const bool softmax = dynamic_cast<const ic::SoftmaxClassifier*>(model) != nullptr;
        pages_.push_back({{"Linear 1: the weights", "Лінійна 1: ваги"}, [this] { PageLinearWeightsSimple(); }});
        pages_.push_back({kind_ == ic::FeatureKind::kRawPixels ? ic::Text{"Linear 2: weight x pixel", "Лінійна 2: вага x піксель"}
                                                                 : ic::Text{"Linear 2: weight x number", "Лінійна 2: вага x число"},
                          [this] { PageLinearProductsSimple(); }});
        pages_.push_back({{"Linear 3: the scores", "Лінійна 3: бали"}, [this] { PageLinearScoresSimple(); }});
        pages_.push_back({softmax ? ic::Text{"Linear 4: probabilities", "Лінійна 4: ймовірності"}
                                  : ic::Text{"Linear 4: the margin", "Лінійна 4: запас"},
                          [this] { PageLinearAnswerSimple(); }});
    }

    pages_.push_back({{"Answer", "Відповідь"}, [this] { PageAnswer(); }});
    if (dynamic_cast<const ic::SoftmaxClassifier*>(model) != nullptr ||
        dynamic_cast<const ic::MlpClassifier*>(model) != nullptr || cnn) {
        pages_.push_back({{"How it learns", "Як вона вчиться"}, [this] { PageBackprop(); }});
    }
    // Last, after the answer: the two kinds of network side by side on this picture.
    if (dynamic_cast<const ic::MlpClassifier*>(model) != nullptr || cnn) {
        pages_.push_back({{"MLP or CNN: move the picture", "MLP чи CNN: зсуньте картинку"}, [this] { PageShift(); }});
    }
    // The same step stays open when the image changes, so one stage can be compared
    // across images by flipping through them.
    page_ = std::clamp(previous, 0, static_cast<int>(pages_.size()) - 1);
}

void ExplainPanel::DrawStepBar() {
    for (std::size_t i = 0; i < pages_.size(); ++i) {
        char label[256];
        std::snprintf(label, sizeof(label), "%zu %s", i + 1, pages_[i].title.Get(HelpLanguage()));
        const float width = ImGui::CalcTextSize(label).x + 12.0f;
        if (i > 0) {
            NextInRow(width);
        }
        const bool current = static_cast<int>(i) == page_;
        ImGui::PushStyleColor(ImGuiCol_Button, current ? ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive)
                                                       : ImGui::GetStyleColorVec4(ImGuiCol_FrameBg));
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::SmallButton(label)) {
            page_ = static_cast<int>(i);
        }
        ImGui::PopID();
        ImGui::PopStyleColor();
    }
}

void ExplainPanel::DrawNavigation() {
    ImGui::BeginDisabled(page_ <= 0);
    if (ImGui::Button(L("< Back", "< Назад"), ImVec2(110.0f, 0.0f))) {
        --page_;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("%d / %zu", page_ + 1, pages_.size());
    ImGui::SameLine();
    ImGui::BeginDisabled(page_ + 1 >= static_cast<int>(pages_.size()));
    if (ImGui::Button(L("Next >", "Далі >"), ImVec2(110.0f, 0.0f))) {
        ++page_;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled(L("(or the left and right arrow keys)", "(або стрілки вліво і вправо на клавіатурі)"));
    // The arrow keys turn pages while the panel has focus, which is how a projector demo
    // is easiest to drive.
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::GetIO().WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) && page_ + 1 < static_cast<int>(pages_.size())) {
            ++page_;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) && page_ > 0) {
            --page_;
        }
    }
}

void ExplainPanel::Draw() {
    comparison_.Poll();
    if (!ImGui::Begin(AppShell::kExplain)) {
        ImGui::End();
        return;
    }

    DrawSource();
    Refresh();
    if (!has_image_ || pages_.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("%s", source_ == Source::kLoaded
                                      ? L("Open an image in the Image panel (or drop one on the window), "
                                          "or choose Test image.",
                                          "Відкрийте зображення в панелі Image (або перетягніть його на "
                                          "вікно) чи оберіть «Тестове зображення».")
                                      : L("Load a dataset first.", "Спершу завантажте набір даних."));
        ImGui::End();
        return;
    }

    ImGui::Separator();
    DrawStepBar();
    ImGui::Separator();

    const float footer = ImGui::GetFrameHeightWithSpacing() + 6.0f;
    if (ImGui::BeginChild("page", ImVec2(0.0f, -footer))) {
        page_ = std::clamp(page_, 0, static_cast<int>(pages_.size()) - 1);
        // A new page opens at its top, not where the last one was scrolled to.
        if (page_ != shown_page_) {
            ImGui::SetScrollY(0.0f);
            shown_page_ = page_;
        }
        char title[256];
        std::snprintf(title, sizeof(title), "%d. %s", page_ + 1,
                      pages_[static_cast<std::size_t>(page_)].title.Get(HelpLanguage()));
        Heading(title);
        pages_[static_cast<std::size_t>(page_)].draw();
        // Room under the last line, which otherwise ends flush with the bottom edge.
        ImGui::Dummy(ImVec2(0.0f, ImGui::GetTextLineHeight()));
    }
    ImGui::EndChild();
    DrawNavigation();

    ImGui::End();
}

// --- Common pages ----------------------------------------------------------------------

void ExplainPanel::PageImage() {
    Lead(kImageText);
    Picture("input", input_texture_, input_, kLarge * 1.2f);
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    char value[256];
    Fact(L("Source:", "Джерело:"), image_name_.c_str());
    std::snprintf(value, sizeof(value), L("%d x %d pixels", "%d x %d пікселів"), input_.width, input_.height);
    Fact(L("Size:", "Розмір:"), value);
    Fact(L("Colour:", "Колір:"), input_.channels == 1 ? L("grey, 1 channel", "сіре, 1 канал") : L("colour, 3 channels (R, G, B)", "кольорове, 3 канали (R, G, B)"));
    if (true_label_ >= 0) {
        Fact(L("True class:", "Справжній клас:"), ClassName(true_label_), kGood);
        Fact(L("Seen in training:", "Бачила під час навчання:"), held_out_ ? L("no", "ні") : L("possibly", "можливо"), held_out_ ? kGood : kWarn);
    } else {
        Fact(L("True class:", "Справжній клас:"),
             source_ == Source::kLoaded ? L("unknown (your own image)", "невідомий (ваше власне зображення)")
                                        : L("unknown to this model (other classes)", "невідомий цій моделі (інші класи)"),
             ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    if (active_.Ready()) {
        Fact(L("Model:", "Модель:"), active_.Description().c_str());
    }
    ImGui::EndGroup();
}

void ExplainPanel::PagePreparation() {
    Lead(kPrepareText);
    char caption[256];
    std::snprintf(caption, sizeof(caption), L("before: %d x %d, %s", "до: %d x %d, %s"), input_.width, input_.height,
                  input_.channels == 1 ? L("grey", "сірий") : L("colour", "кольоровий"));
    Captioned("before", input_texture_, input_, kLarge, caption);
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, kLarge * 0.42f));
    Big("->", kAccent);
    ImGui::EndGroup();
    ImGui::SameLine();
    std::snprintf(caption, sizeof(caption), L("after: %d x %d, %s%s", "після: %d x %d, %s%s"), spec_.size, spec_.size,
                  spec_.grayscale ? L("grey", "сірий") : L("colour", "кольоровий"), spec_.equalize ? L(", equalised", ", вирівняне") : "");
    Captioned("after", prepared_texture_, prepared_, kLarge, caption);

    ImGui::Spacing();
    char line[256];
    std::snprintf(line, sizeof(line), L("%d x %d x %d = %d numbers before, %d x %d x %d = %d after", "%d x %d x %d = %d чисел до, %d x %d x %d = %d після"),
                  input_.width, input_.height, input_.channels,
                  input_.width * input_.height * input_.channels, spec_.size, spec_.size,
                  spec_.Channels(), spec_.FeatureCount());
    Fact(L("Size of the table:", "Розмір таблиці:"), line);
    if (spec_.equalize) {
        ImGui::TextDisabled("%s", L("Equalised:", "Вирівняне:"));
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("brightness is stretched so the darkest pixel becomes 0 and the brightest 255; "
               "a pale photo and a dark one end up alike.",
               "яскравість розтягнуто так, що найтемніший піксель стає 0, а найсвітліший 255; "
               "бліде й темне фото стають схожими."));
        ImGui::PopTextWrapPos();
    }
}

void ExplainPanel::PageNumbers() {
    Headline(L("A computer does not see a picture, only numbers: for every dot, how bright it is, from 0 (black) to 1 (white). "
               "On the right are the dots in the yellow frame.",
               "Комп'ютер не бачить картинку - лише числа: для кожної крапки - наскільки вона світла, від 0 (чорна) до 1 "
               "(біла). Праворуч - крапки в жовтій рамці."));
    const ic::Image grey = ic::ToGrayscale(prepared_);
    const int window = std::min(kPatch, std::max(1, grey.width));

    const ImVec4 box = Picture("numbers_image", prepared_texture_, prepared_, kLarge);
    const float pixel = box.z / static_cast<float>(std::max(1, prepared_.width));
    // Pressed and dragged over the picture, the frame moves with the mouse and the table
    // beside it follows at once.
    if (ImGui::IsItemActive() && pixel > 0.0f) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        const int px = static_cast<int>((mouse.x - box.x) / pixel);
        const int py = static_cast<int>((mouse.y - box.y) / pixel);
        patch_x_ = std::clamp(px - window / 2, 0, std::max(0, grey.width - window));
        patch_y_ = std::clamp(py - window / 2, 0, std::max(0, grey.height - window));
    }
    ImGui::GetWindowDrawList()->AddRect(
        ImVec2(box.x + patch_x_ * pixel, box.y + patch_y_ * pixel),
        ImVec2(box.x + (patch_x_ + window) * pixel, box.y + (patch_y_ + window) * pixel),
        IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);

    ImGui::SameLine(0.0f, 20.0f);
    std::vector<float> values(static_cast<std::size_t>(window * window));
    for (int y = 0; y < window; ++y) {
        for (int x = 0; x < window; ++x) {
            values[static_cast<std::size_t>(y * window + x)] =
                grey.pixels[static_cast<std::size_t>(patch_y_ + y) * grey.width + patch_x_ + x] / 255.0f;
        }
    }
    ImGui::BeginGroup();
    NumberGrid("patch", values.data(), window, window, 42.0f, 0.0f, 1.0f, false, "%.2f");
    ImGui::TextDisabled(L("pixels %d..%d across, %d..%d down", "пікселі %d..%d по горизонталі, %d..%d по вертикалі"), patch_x_, patch_x_ + window - 1, patch_y_,
                        patch_y_ + window - 1);
    ImGui::EndGroup();

    ImGui::Spacing();
    Note({"Press and drag over the picture: the frame follows the mouse and the table changes "
          "with it.",
          "Натисніть і ведіть мишею по зображенню: рамка рухається за нею, а таблиця змінюється "
          "разом із нею."});
    if (prepared_.channels == 3) {
        Note({"For a colour image there are three such tables, one each for red, green and "
              "blue; shown here is their brightness.",
              "Для кольорового зображення таких таблиць три - для червоного, зеленого і "
              "синього; тут показано їхню яскравість."});
    }
}

void ExplainPanel::PageRaw() {
    Lead(kRawText);
    const int channels = spec_.Channels();
    char text[256];
    std::snprintf(text, sizeof(text), L("%d x %d pixels x %d = %zu numbers", "%d x %d пікселів x %d = %zu чисел"),
                  spec_.size, spec_.size, channels, features_.size());
    Big(text, kAccent);
    if (channels == 3) {
        Note({"The model was trained on colour images, so every pixel is three numbers side by "
              "side: red, green and blue. In a black-and-white picture the three are equal.",
              "Модель навчалась на кольорових зображеннях, тому кожен піксель - це три числа "
              "поспіль: червоний, зелений і синій. У чорно-білої картинки всі три однакові."});
    }
    ImGui::Spacing();

    // The first pixel, the brightest ones of the framed part, and the last pixel.
    const auto side = static_cast<std::size_t>(spec_.size);
    const auto step = static_cast<std::size_t>(channels);
    std::vector<std::size_t> framed;
    for (int y = patch_y_; y < patch_y_ + kPatch && static_cast<std::size_t>(y) < side; ++y) {
        for (int x = patch_x_; x < patch_x_ + kPatch && static_cast<std::size_t>(x) < side; ++x) {
            framed.push_back(static_cast<std::size_t>(y) * side + static_cast<std::size_t>(x));
        }
    }
    std::sort(framed.begin(), framed.end(),
              [&](std::size_t a, std::size_t b) { return features_[a * step] > features_[b * step]; });
    framed.resize(std::min<std::size_t>(framed.size(), 4));
    std::sort(framed.begin(), framed.end());
    std::vector<std::size_t> pixels = {0};
    pixels.insert(pixels.end(), framed.begin(), framed.end());
    pixels.push_back(side * side - 1);

    if (ImGui::BeginTable("raw_examples", 3,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("numbers in the list", "номери у списку"));
        ImGui::TableSetupColumn(L("pixel", "піксель"));
        ImGui::TableSetupColumn(L("value", "значення"));
        ImGui::TableHeadersRow();
        for (std::size_t pixel : pixels) {
            const std::size_t first = pixel * step;
            if (first + step > features_.size()) {
                continue;
            }
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (channels == 1) {
                ImGui::Text("x%zu", first + 1);
            } else {
                ImGui::Text("x%zu, x%zu, x%zu", first + 1, first + 2, first + 3);
            }
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%zu, %zu", pixel % side, pixel / side);
            ImGui::TableSetColumnIndex(2);
            if (channels == 1) {
                ImGui::TextColored(kAccent, "%.3f", features_[first]);
            } else {
                ImGui::TextColored(kAccent, L("R %.3f   G %.3f   B %.3f", "червоний %.3f   зелений %.3f   синій %.3f"),
                                   features_[first], features_[first + 1], features_[first + 2]);
            }
        }
        ImGui::EndTable();
    }
    if (channels == 1) {
        std::snprintf(text, sizeof(text), L("pixel (x, y) is number y x %d + x + 1", "піксель (x, y) - це число номер y x %d + x + 1"),
                      spec_.size);
    } else {
        std::snprintf(text, sizeof(text),
                      L("pixel (x, y) is numbers 3 x (y x %d + x) + 1, + 2, + 3",
                        "піксель (x, y) - це числа номер 3 x (y x %d + x) + 1, + 2, + 3"),
                      spec_.size);
    }
    Fact(L("Rule:", "Правило:"), text);
}

void ExplainPanel::PageVector() {
    Lead(kVectorText);
    char text[256];
    std::snprintf(text, sizeof(text), L("%zu numbers", "%zu чисел"), features_.size());
    Big(text, kAccent);
    ImGui::Spacing();

    // Raw colour pixels are listed per pixel, its three numbers together: listed one by
    // one they read as the same pixel three times in three colours.
    if (kind_ == ic::FeatureKind::kRawPixels && spec_.Channels() == 3) {
        const std::size_t pixels = features_.size() / 3;
        std::vector<std::size_t> order(pixels);
        std::iota(order.begin(), order.end(), std::size_t{0});
        const auto brightness = [&](std::size_t p) {
            return features_[p * 3] + features_[p * 3 + 1] + features_[p * 3 + 2];
        };
        const std::size_t shown = std::min<std::size_t>(8, pixels);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
                          [&](std::size_t a, std::size_t b) { return brightness(a) > brightness(b); });
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown));
        Note({"The brightest pixels; each is three numbers, red, green and blue.",
              "Найяскравіші пікселі; кожен - це три числа: червоний, зелений і синій."});
        if (ImGui::BeginTable("vector_pixels", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                                                      ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn(L("numbers", "номери"));
            ImGui::TableSetupColumn(L("pixel", "піксель"));
            ImGui::TableSetupColumn(L("value", "значення"));
            ImGui::TableHeadersRow();
            const auto side = static_cast<std::size_t>(spec_.size);
            for (std::size_t i = 0; i < shown; ++i) {
                const std::size_t p = order[i];
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("x%zu, x%zu, x%zu", p * 3 + 1, p * 3 + 2, p * 3 + 3);
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%zu, %zu", p % side, p / side);
                ImGui::TableSetColumnIndex(2);
                ImGui::TextColored(kAccent, L("R %.3f   G %.3f   B %.3f", "червоний %.3f   зелений %.3f   синій %.3f"),
                                   features_[p * 3], features_[p * 3 + 1], features_[p * 3 + 2]);
            }
            ImGui::EndTable();
        }
        ImGui::TextDisabled(L("... and %zu more pixels", "... і ще %zu пікселів"), pixels - shown);
        return;
    }

    if (kind_ == ic::FeatureKind::kHog) {
        DrawHogList();
        ImGui::Spacing();
        Note({"The largest of them:", "Найбільші з них:"});
    }

    std::vector<std::size_t> order(features_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const std::size_t shown = std::min<std::size_t>(10, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
                      [&](std::size_t a, std::size_t b) { return std::abs(features_[a]) > std::abs(features_[b]); });
    std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown));
    if (ImGui::BeginTable("vector", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                                           ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("number", "номер"));
        ImGui::TableSetupColumn(L("what it measures", "що вимірює"));
        ImGui::TableSetupColumn(L("value", "значення"));
        ImGui::TableHeadersRow();
        for (std::size_t i = 0; i < shown; ++i) {
            const std::size_t index = order[i];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Text("x%zu", index + 1);
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(
                LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), index, spec_).c_str());
            ImGui::TableSetColumnIndex(2);
            ImGui::TextColored(kAccent, "%.3f", features_[index]);
        }
        ImGui::EndTable();
    }
    ImGui::TextDisabled(L("... and %zu more numbers", "... і ще %zu чисел"), features_.size() - shown);
}

void ExplainPanel::PageNoModel() {
    Lead(kNoModelText);
}

}  // namespace gui
