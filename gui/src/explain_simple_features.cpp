// HOG and PCA in the simple layout: one sentence, big pictures and one visible proof per
// step. The detailed, clickable calculation of each step stays available under Details.
// The words are kept the same on every page: a "square" is HOG's 8x8 cell, a "direction"
// one of its 9 bins, a "group" a block of 2x2 squares, a "pattern" one PCA component.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/features.h"
#include "ic/pca.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

constexpr float kRadiansPerDegree = 3.14159265f / 180.0f;
const ImVec4 kYours(0.45f, 0.75f, 1.0f, 1.0f);
const ImVec4 kDim(1.0f, 0.70f, 0.35f, 1.0f);
const ImVec4 kResult(0.40f, 0.90f, 0.55f, 1.0f);
const ImU32 kGroupColour = IM_COL32(110, 190, 255, 255);

// "+4 patterns", with the Ukrainian form the count asks for.
std::string PatternsAdded(int count) {
    if (HelpLanguage() != ic::Language::kUkrainian) {
        return Format(count == 1 ? "+%d pattern" : "+%d patterns", count);
    }
    const int ones = count % 10;
    const int tens = count % 100;
    const char* word = ones == 1 && tens != 11 ? "шаблон" : ones >= 2 && ones <= 4 && (tens < 12 || tens > 14) ? "шаблони" : "шаблонів";
    return Format("+%d %s", count, word);
}

// A short line drawn along an edge of the given direction, as an icon.
void EdgeIcon(ImDrawList* draw, ImVec2 centre, float half, int bin, ImU32 colour) {
    const float edge = ((static_cast<float>(bin) + 0.5f) * 180.0f / ic::kHogBins + 90.0f) * kRadiansPerDegree;
    const ImVec2 along(std::cos(edge) * half, std::sin(edge) * half);
    draw->AddLine(ImVec2(centre.x - along.x, centre.y - along.y), ImVec2(centre.x + along.x, centre.y + along.y), colour, 2.0f);
}

// A square's 9 directions as bars, each with its direction drawn under it as a line.
void DirectionBars(const char* id, const float* values, float bar, float height, float largest, const ImVec4& colour) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float icons = std::max(14.0f, bar * 0.6f);
    ImGui::InvisibleButton(id, ImVec2(bar * ic::kHogBins, height + icons + 4.0f));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + bar * ic::kHogBins, origin.y + height), IM_COL32(18, 20, 28, 255));
    for (int bin = 0; bin < ic::kHogBins; ++bin) {
        const float share = largest > 0.0f ? std::clamp(values[bin] / largest, 0.0f, 1.0f) : 0.0f;
        const float left = origin.x + static_cast<float>(bin) * bar;
        draw->AddRectFilled(ImVec2(left + 2.0f, origin.y + height * (1.0f - share)), ImVec2(left + bar - 2.0f, origin.y + height),
                            ImGui::GetColorU32(colour));
        EdgeIcon(draw, ImVec2(left + bar * 0.5f, origin.y + height + 2.0f + icons * 0.5f), icons * 0.4f, bin, IM_COL32(220, 222, 235, 255));
    }
    // A square of plain background has no edges at all; say so rather than leave an empty
    // chart that looks broken.
    if (std::all_of(values, values + ic::kHogBins, [&](float v) { return v <= largest * 0.02f; })) {
        const char* empty = L("empty: no edges here", "порожньо: тут немає країв");
        const ImVec2 size = ImGui::CalcTextSize(empty);
        draw->AddText(ImVec2(origin.x + (bar * ic::kHogBins - size.x) * 0.5f, origin.y + (height - size.y) * 0.5f),
                      ImGui::GetColorU32(ImGuiCol_TextDisabled), empty);
    }
}

// A small map of the 4x4 squares with one group of 2x2 outlined.
void GroupMap(ImDrawList* draw, ImVec2 origin, float side, int cells, int group_x, int group_y, bool chosen) {
    const float cell = side / static_cast<float>(cells);
    draw->AddRectFilled(origin, ImVec2(origin.x + side, origin.y + side), IM_COL32(24, 26, 36, 255));
    for (int i = 0; i <= cells; ++i) {
        const float at = static_cast<float>(i) * cell;
        draw->AddLine(ImVec2(origin.x + at, origin.y), ImVec2(origin.x + at, origin.y + side), IM_COL32(80, 85, 105, 255));
        draw->AddLine(ImVec2(origin.x, origin.y + at), ImVec2(origin.x + side, origin.y + at), IM_COL32(80, 85, 105, 255));
    }
    draw->AddRectFilled(ImVec2(origin.x + cell * static_cast<float>(group_x), origin.y + cell * static_cast<float>(group_y)),
                        ImVec2(origin.x + cell * static_cast<float>(group_x + 2), origin.y + cell * static_cast<float>(group_y + 2)),
                        chosen ? IM_COL32(110, 190, 255, 150) : IM_COL32(110, 190, 255, 70));
}

// A group's size: the square root of the sum of the squares of its 36 numbers, as HOG
// computes it before dividing.
float GroupSize(const ic::HogCells& cells, int group_x, int group_y) {
    double sum = 0.0;
    for (int q = 0; q < 4; ++q) {
        for (int bin = 0; bin < ic::kHogBins; ++bin) {
            const double v = cells.At(group_x + q % 2, group_y + q / 2, bin);
            sum += v * v;
        }
    }
    return static_cast<float>(std::sqrt(sum) + 1e-6);
}

const ic::Text kTermsNote = {
    "In the detailed calculation below a square is called a cell, a direction a bin, and a group a block.",
    "У докладному розрахунку нижче квадрат називається «клітинкою», напрямок - «кошиком», а група - «блоком»."};

}  // namespace

// --- HOG -------------------------------------------------------------------------------------

void ExplainPanel::PageHogSimpleEdges() {
    Headline(L("First the program looks for edges: the places where light suddenly turns into dark.",
               "Спершу програма шукає краї - місця, де світле різко переходить у темне."));
    constexpr float kSide = 190.0f;
    ImGui::BeginGroup();
    Picture("hog_simple_image", hog_grey_texture_, hog_grey_, kSide);
    Caption(L("your picture", "ваша картинка"), kYours);
    ImGui::EndGroup();
    Arrow(kSide);
    ImGui::BeginGroup();
    Picture("hog_simple_edges", gradient_texture_, ic::Image{}, kSide);
    Caption(L("its edges", "її краї"), kResult);
    ImGui::EndGroup();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("Inside the stroke and on the background the brightness does not change, so they are dark on the "
                             "right. Only the outline of the stroke lights up: that is all HOG will look at.",
                             "Усередині риски й на тлі яскравість не змінюється, тож праворуч там темно. Світиться лише "
                             "обвідка риски: тільки на неї HOG і дивитиметься."));
    ImGui::PopTextWrapPos();
    WordFormula({{L("edge at a dot", "край у крапці"), kResult},
                 {L(" = how much brighter its neighbour on the right is than on the left, and the one below than the one above",
                    " = наскільки сусід праворуч яскравіший за лівого, а нижній - за верхнього"),
                  TextColour()}});
    if (Details("hog_edges")) {
        PageHogEdges();
    }
}

void ExplainPanel::PageHogSimpleCells() {
    const int cells = std::max(1, spec_.size / ic::kHogCellSize);
    Headline(Format(L("The picture, %dx%d dots, is cut into squares of 8x8 dots: %d in a row, %d rows, %d squares in all. For "
                      "every square the program writes down which way its edges run and how strong they are.",
                      "Картинку %dx%d крапок ріжуть на квадрати по 8x8 крапок: %d в ряд, %d ряди, усього %d квадратів. Для "
                      "кожного квадрата програма записує, у який бік ідуть його краї і наскільки вони сильні."),
                    spec_.size, spec_.size, cells, cells, cells * cells)
                 .c_str());
    constexpr float kSide = 190.0f;
    ImGui::BeginGroup();
    const ImVec4 box = Picture("hog_simple_grid", hog_grey_texture_, hog_grey_, kSide);
    const bool clicked = ImGui::IsItemClicked();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float cell = box.z / static_cast<float>(cells);
    for (int i = 1; i < cells; ++i) {
        draw->AddLine(ImVec2(box.x + cell * static_cast<float>(i), box.y), ImVec2(box.x + cell * static_cast<float>(i), box.y + box.w),
                      IM_COL32(255, 210, 60, 140));
        draw->AddLine(ImVec2(box.x, box.y + cell * static_cast<float>(i)), ImVec2(box.x + box.z, box.y + cell * static_cast<float>(i)),
                      IM_COL32(255, 210, 60, 140));
    }
    draw->AddRect(ImVec2(box.x + cell * static_cast<float>(hog_cell_x_), box.y + cell * static_cast<float>(hog_cell_y_)),
                  ImVec2(box.x + cell * static_cast<float>(hog_cell_x_ + 1), box.y + cell * static_cast<float>(hog_cell_y_ + 1)),
                  IM_COL32(255, 210, 60, 255), 0.0f, 0, 3.0f);
    if (clicked) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        SelectHogCell(std::clamp(static_cast<int>((mouse.x - box.x) / cell), 0, cells - 1),
                      std::clamp(static_cast<int>((mouse.y - box.y) / cell), 0, cells - 1));
    }
    Caption(Format(L("%d squares (click one)", "%d квадратів (клацніть один)"), cells * cells).c_str(), kYours);
    ImGui::EndGroup();
    Arrow(kSide);
    ImGui::BeginGroup();
    DrawFingerprint("hog_simple_strokes", features_, nullptr, kSide, kResult, &hog_grey_texture_);
    Caption(L("the edges of every square", "краї кожного квадрата"), kResult);
    ImGui::EndGroup();
    ImGui::TextDisabled("%s", L("Each line on the right runs the way the edges of its square run; brighter and longer - a stronger edge.",
                                "Кожна рисочка праворуч іде так, як ідуть краї її квадрата; яскравіша й довша - сильніший край."));

    // The chosen square up close, its 64 dots visible, and its 9 directions as bars.
    Section(L("One square up close", "Один квадрат зблизька"));
    constexpr float kClose = 136.0f;
    ImGui::BeginGroup();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(kClose, kClose));
    if (hog_grey_texture_.Valid() && hog_grey_.width > 0) {
        const float u0 = static_cast<float>(hog_cell_x_ * ic::kHogCellSize) / static_cast<float>(hog_grey_.width);
        const float v0 = static_cast<float>(hog_cell_y_ * ic::kHogCellSize) / static_cast<float>(hog_grey_.height);
        const float u1 = u0 + static_cast<float>(ic::kHogCellSize) / static_cast<float>(hog_grey_.width);
        const float v1 = v0 + static_cast<float>(ic::kHogCellSize) / static_cast<float>(hog_grey_.height);
        draw->AddImage(static_cast<ImTextureID>(hog_grey_texture_.Id()), at, ImVec2(at.x + kClose, at.y + kClose), ImVec2(u0, v0), ImVec2(u1, v1));
        // Its 8x8 dots, so that "8x8" can be counted.
        const float dot = kClose / static_cast<float>(ic::kHogCellSize);
        for (int i = 1; i < ic::kHogCellSize; ++i) {
            draw->AddLine(ImVec2(at.x + dot * static_cast<float>(i), at.y), ImVec2(at.x + dot * static_cast<float>(i), at.y + kClose),
                          IM_COL32(255, 210, 60, 70));
            draw->AddLine(ImVec2(at.x, at.y + dot * static_cast<float>(i)), ImVec2(at.x + kClose, at.y + dot * static_cast<float>(i)),
                          IM_COL32(255, 210, 60, 70));
        }
        draw->AddRect(at, ImVec2(at.x + kClose, at.y + kClose), IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);
    }
    ImGui::TextDisabled("%s", L("8x8 = 64 dots", "8x8 = 64 крапки"));
    ImGui::EndGroup();
    Arrow(kClose);
    ImGui::BeginGroup();
    if (hog_.cells_x > 0 && hog_cell_x_ < hog_.cells_x && hog_cell_y_ < hog_.cells_y) {
        float values[ic::kHogBins];
        float largest = 1e-6f;
        for (int bin = 0; bin < ic::kHogBins; ++bin) {
            values[bin] = hog_.At(hog_cell_x_, hog_cell_y_, bin);
            largest = std::max(largest, values[bin]);
        }
        DirectionBars("hog_close_bars", values, 34.0f, 100.0f, largest, kResult);
        Caption(L("9 numbers: one per direction", "9 чисел: по одному на напрямок"), kResult);
    }
    ImGui::EndGroup();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("An edge can run 9 ways, from upright through slanting to lying flat; the line under each bar shows which. "
                             "The bar's height is how much edge of that direction the square has. So every square becomes 9 numbers.",
                             "Край може йти 9 способами - від вертикального через похилі до горизонтального; рисочка під "
                             "стовпчиком показує, який саме. Висота стовпчика - скільки в квадраті краю такого напрямку. Так "
                             "кожен квадрат стає 9 числами."));
    ImGui::PopTextWrapPos();
    if (Details("hog_cells")) {
        Note(kTermsNote);
        PageHogCells();
    }
}

void ExplainPanel::PageHogSimpleBlocks() {
    Headline(L("The same shape can come out bright or pale: a digit in marker or in pencil, a photo in sun or in shade. A pale one "
               "has weaker edges, so all its "
               "numbers are smaller, and the model could take that for a different shape. To prevent it, the numbers are "
               "evened out.",
               "Та сама форма буває яскравою або блідою: цифра маркером чи олівцем, фото на сонці чи в тіні. У блідої краї "
               "слабші, тож усі її числа "
               "менші, і модель могла б прийняти це за іншу форму. Щоб цього не було, числа вирівнюють."));
    const int cells = std::max(1, spec_.size / ic::kHogCellSize);
    const int groups = std::max(1, cells - 1);
    const int gx = std::clamp(hog_block_x_, 0, groups - 1);
    const int gy = std::clamp(hog_block_y_, 0, groups - 1);

    constexpr float kSide = 130.0f;
    ImGui::BeginGroup();
    Picture("hog_simple_bright", hog_grey_texture_, hog_grey_, kSide);
    Caption(L("bright", "яскрава"), kYours);
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 30.0f);
    ImGui::BeginGroup();
    Picture("hog_simple_dark", hog_dark_texture_, ic::Image{}, kSide);
    Caption(L("the same, pale (half as bright)", "та сама, бліда (вдвічі темніша)"), kDim);
    ImGui::EndGroup();

    // The strongest number of the chosen group, in both pictures, before and after.
    const bool counted = hog_.cells_x == cells && hog_dark_cells_.cells_x == cells;
    float bright_value = 0.0f;
    float dim_value = 0.0f;
    if (counted) {
        for (int q = 0; q < 4; ++q) {
            for (int bin = 0; bin < ic::kHogBins; ++bin) {
                const float v = hog_.At(gx + q % 2, gy + q / 2, bin);
                if (v > bright_value) {
                    bright_value = v;
                    dim_value = hog_dark_cells_.At(gx + q % 2, gy + q / 2, bin);
                }
            }
        }
    }
    Section(L("1. Before evening out, the numbers differ", "1. До вирівнювання числа різні"));
    if (counted) {
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
        ImGui::TextUnformatted(L("The strongest edge in the blue group below:", "Найсильніший край у синій групі нижче:"));
        ImGui::TextColored(kYours, L("bright: %.0f", "яскрава: %.0f"), bright_value);
        ImGui::SameLine(0.0f, 30.0f);
        ImGui::TextColored(kDim, L("pale: %.0f", "бліда: %.0f"), dim_value);
        ImGui::PopFont();
        ImGui::TextDisabled("%s", L("The same shape, but the pale one's numbers are about half as large.",
                                    "Та сама форма, але числа блідої приблизно вдвічі менші."));
    }

    Section(L("2. Squares are taken in groups of 2x2", "2. Квадрати беруть групами 2x2"));
    {
        // The picture with the chosen group, and all nine groups as small maps.
        ImGui::BeginGroup();
        const ImVec4 box = Picture("hog_simple_group", hog_grey_texture_, hog_grey_, kSide);
        ImDrawList* draw = ImGui::GetWindowDrawList();
        const float cell = box.z / static_cast<float>(cells);
        for (int i = 1; i < cells; ++i) {
            draw->AddLine(ImVec2(box.x + cell * static_cast<float>(i), box.y), ImVec2(box.x + cell * static_cast<float>(i), box.y + box.w),
                          IM_COL32(255, 210, 60, 110));
            draw->AddLine(ImVec2(box.x, box.y + cell * static_cast<float>(i)), ImVec2(box.x + box.z, box.y + cell * static_cast<float>(i)),
                          IM_COL32(255, 210, 60, 110));
        }
        draw->AddRect(ImVec2(box.x + cell * static_cast<float>(gx), box.y + cell * static_cast<float>(gy)),
                      ImVec2(box.x + cell * static_cast<float>(gx + 2), box.y + cell * static_cast<float>(gy + 2)), kGroupColour, 0.0f, 0, 3.0f);
        ImGui::TextDisabled("%s", L("blue: one group, 4 squares", "синє - одна група, 4 квадрати"));
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 30.0f);
        ImGui::BeginGroup();
        constexpr float kMap = 44.0f;
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("hog_group_maps", ImVec2((kMap + 6.0f) * static_cast<float>(groups), (kMap + 6.0f) * static_cast<float>(groups)));
        const bool hovered = ImGui::IsItemHovered();
        for (int y = 0; y < groups; ++y) {
            for (int x = 0; x < groups; ++x) {
                const ImVec2 at(origin.x + static_cast<float>(x) * (kMap + 6.0f), origin.y + static_cast<float>(y) * (kMap + 6.0f));
                GroupMap(draw, at, kMap, cells, x, y, x == gx && y == gy);
                if (hovered && ImGui::IsMouseHoveringRect(at, ImVec2(at.x + kMap, at.y + kMap)) && ImGui::IsMouseClicked(0)) {
                    hog_block_x_ = x;
                    hog_block_y_ = y;
                }
            }
        }
        ImGui::TextDisabled(Format(L("all %d groups (click one)", "усі %d груп (клацніть одну)"), groups * groups).c_str());
        ImGui::EndGroup();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(Format(L("A group is 4 neighbouring squares. The next group is one square further to the right or down, so "
                                        "groups overlap and most squares belong to several. On %dx%d squares that gives %dx%d = %d groups.",
                                        "Група - це 4 сусідні квадрати. Наступна група - на один квадрат правіше чи нижче, тож групи "
                                        "накладаються, і більшість квадратів належить кільком. На %dx%d квадратах виходить %dx%d = %d груп."),
                                      cells, cells, groups, groups, groups * groups)
                                   .c_str());
        ImGui::PopTextWrapPos();
    }

    Section(L("3. Every number is divided by the strength of its group", "3. Кожне число ділять на силу його групи"));
    WordFormula({{L("number after", "число після"), kResult},
                 {" = ", TextColour()},
                 {L("number before", "число до"), kYours},
                 {" / ", TextColour()},
                 {L("strength of the whole group", "сила всієї групи"), kDim}});
    if (counted) {
        const float bright_size = GroupSize(hog_, gx, gy);
        const float dim_size = GroupSize(hog_dark_cells_, gx, gy);
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
        ImGui::TextColored(kYours, L("bright: %.0f / %.0f = %.3f", "яскрава: %.0f / %.0f = %.3f"), bright_value, bright_size,
                           bright_value / bright_size);
        ImGui::TextColored(kDim, L("pale:   %.0f / %.0f = %.3f", "бліда:   %.0f / %.0f = %.3f"), dim_value, dim_size, dim_value / dim_size);
        ImGui::PopFont();
        const bool same = std::abs(bright_value / bright_size - dim_value / dim_size) < 0.02f;
        Big(same ? L("After dividing, the same number!", "Після ділення - те саме число!")
                 : L("After dividing, nearly the same number.", "Після ділення - майже те саме число."),
            kResult);
        ImGui::TextDisabled("%s", L("The strength of a group: the square root of the sum of the squares of its 36 numbers. The pale "
                                    "group is half as strong, so its halved numbers come out the same.",
                                    "Сила групи - корінь із суми квадратів її 36 чисел. Бліда група вдвічі слабша, тож її вдвічі "
                                    "менші числа після ділення виходять такими самими."));
    }

    Section(L("Result: the same edge map", "Результат: однакова карта країв"));
    ImGui::BeginGroup();
    DrawFingerprint("hog_simple_bright_strokes", features_, nullptr, kSide, kResult, &hog_grey_texture_);
    Caption(L("bright", "яскрава"), kYours);
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 30.0f);
    ImGui::BeginGroup();
    DrawFingerprint("hog_simple_dark_strokes", hog_dark_features_, nullptr, kSide, kResult, &hog_dark_texture_);
    Caption(L("pale", "бліда"), kDim);
    ImGui::EndGroup();
    double apart = 0.0;
    double size = 0.0;
    for (std::size_t i = 0; i < features_.size() && i < hog_dark_features_.size(); ++i) {
        apart += std::abs(features_[i] - hog_dark_features_[i]);
        size += std::abs(features_[i]);
    }
    ImGui::TextDisabled(L("They differ by %.1f%% on average, only because the pale picture's brightness was rounded to whole numbers.",
                          "Вони різняться в середньому на %.1f%% - лише тому, що яскравість блідої заокруглено до цілих."),
                        size > 0.0 ? apart / size * 100.0 : 0.0);
    if (Details("hog_blocks")) {
        Note(kTermsNote);
        PageHogBlocks();
    }
}

void ExplainPanel::PageHogSimpleVector() {
    const int cells = std::max(1, spec_.size / ic::kHogCellSize);
    const int groups = std::max(1, cells - 1);
    const std::size_t per_group = 4 * ic::kHogBins;
    if (features_.size() < per_group * static_cast<std::size_t>(groups * groups)) {
        PageVector();
        return;
    }
    Headline(Format(L("All the classifier gets is one long row of %zu numbers. Here is how it is put together.",
                      "Усе, що отримує класифікатор, - один довгий ряд із %zu чисел. Ось як він складається."),
                    features_.size())
                 .c_str());
    WordFormula({{Format(L("%d groups", "%d груп"), groups * groups), kYours},
                 {" x ", TextColour()},
                 {L("4 squares in a group", "4 квадрати в групі"), kDim},
                 {" x ", TextColour()},
                 {L("9 directions in a square", "9 напрямків у квадраті"), kResult},
                 {Format(L(" = %zu numbers", " = %zu числа"), features_.size()), TextColour()}});

    const int gx = std::clamp(hog_block_x_, 0, groups - 1);
    const int gy = std::clamp(hog_block_y_, 0, groups - 1);
    const int group = gy * groups + gx;
    Section(Format(L("Group %d of %d (point at the row below to choose another)", "Група %d з %d (наведіть на ряд нижче, щоб обрати іншу)"),
                   group + 1, groups * groups)
                .c_str());
    constexpr float kSide = 150.0f;
    ImGui::BeginGroup();
    const ImVec4 box = Picture("hog_vector_group", hog_grey_texture_, hog_grey_, kSide);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float cell = box.z / static_cast<float>(cells);
    for (int i = 1; i < cells; ++i) {
        draw->AddLine(ImVec2(box.x + cell * static_cast<float>(i), box.y), ImVec2(box.x + cell * static_cast<float>(i), box.y + box.w),
                      IM_COL32(255, 210, 60, 110));
        draw->AddLine(ImVec2(box.x, box.y + cell * static_cast<float>(i)), ImVec2(box.x + box.z, box.y + cell * static_cast<float>(i)),
                      IM_COL32(255, 210, 60, 110));
    }
    draw->AddRect(ImVec2(box.x + cell * static_cast<float>(gx), box.y + cell * static_cast<float>(gy)),
                  ImVec2(box.x + cell * static_cast<float>(gx + 2), box.y + cell * static_cast<float>(gy + 2)), kGroupColour, 0.0f, 0, 3.0f);
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 24.0f);
    // The group's 36 numbers, square by square, laid out as the squares lie.
    ImGui::BeginGroup();
    const char* corners[4] = {L("top left", "ліворуч угорі"), L("top right", "праворуч угорі"), L("bottom left", "ліворуч унизу"),
                              L("bottom right", "праворуч унизу")};
    float largest = 1e-6f;
    for (std::size_t i = 0; i < per_group; ++i) {
        largest = std::max(largest, features_[static_cast<std::size_t>(group) * per_group + i]);
    }
    for (int q = 0; q < 4; ++q) {
        if (q % 2 == 1) {
            ImGui::SameLine(0.0f, 18.0f);
        }
        ImGui::BeginGroup();
        ImGui::TextDisabled("%s", corners[q]);
        ImGui::PushID(q);
        DirectionBars("square", features_.data() + static_cast<std::size_t>(group) * per_group + static_cast<std::size_t>(q) * ic::kHogBins, 18.0f,
                      44.0f, largest, kResult);
        ImGui::PopID();
        ImGui::EndGroup();
    }
    ImGui::EndGroup();
    ImGui::TextDisabled("%s", L("The group's 36 numbers: 4 squares, 9 directions each, already evened out.",
                                "36 чисел групи: 4 квадрати по 9 напрямків, уже вирівняні."));

    Section(L("The whole row", "Увесь ряд"));
    const float width = std::max(360.0f, ImGui::GetContentRegionAvail().x - 10.0f);
    const float height = 80.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("hog_vector_row", ImVec2(width, height + ImGui::GetTextLineHeightWithSpacing()));
    const float bar = width / static_cast<float>(features_.size());
    float top = 1e-6f;
    for (float value : features_) {
        top = std::max(top, value);
    }
    for (int g = 0; g < groups * groups; ++g) {
        const float left = origin.x + static_cast<float>(g) * static_cast<float>(per_group) * bar;
        const float right = left + static_cast<float>(per_group) * bar;
        draw->AddRectFilled(ImVec2(left, origin.y), ImVec2(right, origin.y + height),
                            g == group ? IM_COL32(110, 190, 255, 50) : (g % 2 == 0 ? IM_COL32(60, 66, 90, 120) : IM_COL32(45, 50, 70, 120)));
        const std::string label = Format(L("group %d", "група %d"), g + 1);
        if (ImGui::CalcTextSize(label.c_str()).x < right - left - 4.0f) {
            draw->AddText(ImVec2(left + 3.0f, origin.y + height + 2.0f), g == group ? kGroupColour : ImGui::GetColorU32(ImGuiCol_TextDisabled),
                          label.c_str());
        }
    }
    for (std::size_t i = 0; i < features_.size(); ++i) {
        const float x = origin.x + static_cast<float>(i) * bar;
        const float y = origin.y + height * (1.0f - std::clamp(features_[i] / top, 0.0f, 1.0f));
        draw->AddRectFilled(ImVec2(x, y), ImVec2(x + std::max(1.0f, bar - 0.5f), origin.y + height),
                            static_cast<int>(i / per_group) == group ? kGroupColour : IM_COL32(230, 190, 90, 220));
    }
    if (ImGui::IsItemHovered()) {
        const auto i = std::min(features_.size() - 1, static_cast<std::size_t>(std::max(0.0f, (ImGui::GetIO().MousePos.x - origin.x) / bar)));
        const int g = static_cast<int>(i / per_group);
        hog_block_x_ = g % groups;
        hog_block_y_ = g / groups;
        ImGui::SetTooltip("%s\n%.3f", LocalFeature(ic::FeatureKind::kHog, i, spec_).c_str(), features_[i]);
    }
    ImGui::TextDisabled("%s", L("Each bar is one number, in the order the classifier gets them; blue: the group shown above.",
                                "Кожен стовпчик - одне число, у тому порядку, в якому їх отримує класифікатор; синім - група вище."));
}

// --- PCA -------------------------------------------------------------------------------------

void ExplainPanel::PagePcaSimplePatterns() {
    if (component_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Headline(L("In training the program looked through the training pictures and found two things: the average picture, and 32 "
               "patterns - the typical ways the pictures differ from it.",
               "Під час навчання програма переглянула навчальні картинки й знайшла дві речі: середню картинку і 32 шаблони - "
               "типові способи, якими картинки від неї відрізняються."));
    ImGui::BeginGroup();
    Picture("pca_simple_mean", mean_texture_, ic::Image{}, 130.0f);
    Caption(L("the average", "середня"), kYours);
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 30.0f);
    ImGui::BeginGroup();
    constexpr float kSide = 84.0f;
    const std::size_t shown = std::min<std::size_t>(8, component_textures_.size());
    for (std::size_t c = 0; c < shown; ++c) {
        if (c % 4 != 0) {
            ImGui::SameLine(0.0f, 10.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(c));
        Picture("pattern", *component_textures_[c], ic::Image{}, kSide);
        ImGui::PopID();
        ImGui::TextDisabled(L("pattern %zu", "шаблон %zu"), c + 1);
        ImGui::EndGroup();
    }
    ImGui::EndGroup();
    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.40f, 1.0f), "%s", L("red: this pattern adds light here", "червоне - цей шаблон додає тут світла"));
    ImGui::SameLine(0.0f, 20.0f);
    ImGui::TextColored(ImVec4(0.45f, 0.60f, 1.0f, 1.0f), "%s", L("blue: takes light away", "синє - забирає світло"));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("The first patterns are the most important: they describe the biggest differences between the training "
                             "pictures. Every next one adds a smaller detail. Shown: the first 8 of 32.",
                             "Перші шаблони найважливіші: вони описують найбільші відмінності між навчальними картинками. Кожен "
                             "наступний додає дрібнішу деталь. Показано перші 8 із 32."));
    ImGui::PopTextWrapPos();
    if (Details("pca_patterns")) {
        PagePcaLearned();
    }
}

void ExplainPanel::PagePcaSimpleAmounts() {
    if (component_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Headline(L("The program asks your picture 32 questions: \"how much are you like pattern 1? like pattern 2? ...\" The 32 "
               "answers are 32 numbers, and they are all the classifier gets.",
               "Програма ставить вашій картинці 32 запитання: «наскільки ти схожа на шаблон 1? на шаблон 2? ...». 32 "
               "відповіді - це 32 числа, і це все, що отримує класифікатор."));
    constexpr float kSide = 140.0f;
    ImGui::BeginGroup();
    Picture("pca_simple_yours", prepared_texture_, prepared_, kSide);
    Caption(L("your picture", "ваша картинка"), kYours);
    ImGui::EndGroup();
    Arrow(kSide);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, kSide * 0.15f));
    constexpr float kBars = 320.0f;
    DrawFingerprint("pca_simple_bars", features_, nullptr, kBars, kResult);
    const char* last = L("pattern 32", "шаблон 32");
    const ImVec2 under = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddText(under, ImGui::GetColorU32(ImGuiCol_TextDisabled), L("pattern 1", "шаблон 1"));
    ImGui::GetWindowDrawList()->AddText(ImVec2(under.x + kBars - ImGui::CalcTextSize(last).x, under.y), ImGui::GetColorU32(ImGuiCol_TextDisabled), last);
    ImGui::Dummy(ImVec2(kBars, ImGui::GetTextLineHeight()));
    Caption(L("32 answers: up - like it, down - like its opposite", "32 відповіді: вгору - схожа, вниз - схожа на протилежне"), kResult);
    ImGui::EndGroup();

    // The strongest answers, each pattern turned the way the picture resembles it, with the
    // picture's outline laid over it so the likeness can be seen.
    Section(L("The three strongest answers", "Три найсильніші відповіді"));
    const float strongest = pca_top_.empty() ? 1.0f : std::max(1e-6f, std::abs(features_[pca_top_.front()]));
    for (std::size_t i = 0; i < pca_top_.size() && i < pca_top_textures_.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0f, 30.0f);
        }
        const std::size_t c = pca_top_[i];
        const float amount = features_[c];
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(i));
        const ImVec4 box = Picture("answer", *pca_top_textures_[i], ic::Image{}, 110.0f);
        ImGui::PopID();
        ImGui::GetWindowDrawList()->AddImage(static_cast<ImTextureID>(prepared_texture_.Id()), ImVec2(box.x, box.y),
                                             ImVec2(box.x + box.z, box.y + box.w), ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, 90));
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.3f);
        ImGui::TextColored(kResult, "%+.2f", amount);
        ImGui::PopFont();
        ImGui::TextDisabled(amount >= 0.0f ? L("pattern %zu", "шаблон %zu") : L("pattern %zu, turned over", "шаблон %zu, обернений"), c + 1);
        ImGui::TextDisabled("%s", std::abs(amount) >= 0.6f * strongest ? L("very much like it", "дуже схожа") : L("somewhat like it", "трохи схожа"));
        ImGui::EndGroup();
    }
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("Your picture is laid faintly over each pattern: where its stroke falls on red, it matches. A minus means "
                             "the picture matches the pattern turned over, red and blue swapped, so it is shown turned over.",
                             "Ваша картинка ледь видно накладена на кожен шаблон: де її риска лягає на червоне, там збіг. Мінус "
                             "означає, що картинка схожа на шаблон навпаки - з червоним і синім, поміняними місцями, тож його так "
                             "і показано."));
    ImGui::PopTextWrapPos();
    WordFormula({{L("answer for a pattern", "відповідь для шаблону"), kResult},
                 {L(" = the sum over every dot of ", " = сума по всіх крапках: "), TextColour()},
                 {L("(your brightness - the average brightness)", "(ваша яскравість - середня яскравість)"), kYours},
                 {L(" x the pattern there", " x шаблон у цій крапці"), TextColour()}});
    if (Details("pca_amounts")) {
        PagePcaAmount();
    }
}

void ExplainPanel::PagePcaSimpleRebuild() {
    if (component_textures_.empty() || pca_steps_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Headline(L("From the 32 numbers the picture can be put back together: the average, plus each pattern as much as the "
               "number says. The result is a blurred copy - and that blurred copy is all the model sees.",
               "З 32 чисел картинку можна скласти назад: середня плюс кожен шаблон стільки, скільки каже число. Виходить "
               "розмита копія - і саме цю розмиту копію «бачить» модель."));
    // Every step and the original on one line: the pictures shrink to fit the panel.
    const float pictures = static_cast<float>(pca_steps_textures_.size() + 1);
    const float arrows = (pictures - 1.0f) * (ImGui::CalcTextSize("->").x * 2.0f + 12.0f);
    const float kSide = std::clamp((ImGui::GetContentRegionAvail().x - arrows - 8.0f) / pictures, 48.0f, 110.0f);
    for (std::size_t i = 0; i < pca_steps_textures_.size(); ++i) {
        if (i > 0) {
            Arrow(kSide, 6.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(i));
        Picture("step", *pca_steps_textures_[i], ic::Image{}, kSide);
        ImGui::PopID();
        const int count = pca_step_counts_[i];
        ImGui::TextDisabled("%s", count == 0 ? L("average", "середня") : PatternsAdded(count).c_str());
        ImGui::EndGroup();
    }
    Arrow(kSide, 6.0f);
    ImGui::BeginGroup();
    Picture("pca_simple_original", prepared_texture_, prepared_, kSide);
    ImGui::TextColored(kYours, "%s", L("original", "оригінал"));
    ImGui::EndGroup();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("The more patterns are added, the closer the copy gets to the original. But even with all 32 the fine "
                             "details are gone for good: what the model cannot see, it cannot use.",
                             "Що більше шаблонів додано, то ближче копія до оригіналу. Але навіть з усіма 32 дрібні деталі "
                             "втрачено назавжди: чого модель не бачить, тим вона й не користується."));
    ImGui::PopTextWrapPos();
    WordFormula({{L("the copy", "копія"), kResult},
                 {" = ", TextColour()},
                 {L("the average", "середня"), kYours},
                 {L(" + number 1 x pattern 1 + number 2 x pattern 2 + ... + number 32 x pattern 32",
                    " + число 1 x шаблон 1 + число 2 x шаблон 2 + ... + число 32 x шаблон 32"),
                  TextColour()}});
    if (Details("pca_rebuild")) {
        PagePcaRebuild();
    }
}

}  // namespace gui
