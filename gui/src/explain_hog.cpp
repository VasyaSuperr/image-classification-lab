#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/features.h"
#include "ic/preprocess.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

namespace gui {

using namespace widgets;

namespace {

constexpr float kDegreesPerBin = 180.0f / static_cast<float>(ic::kHogBins);
constexpr float kRadiansPerDegree = static_cast<float>(std::numbers::pi) / 180.0f;

const ImU32 kEdgeLine = IM_COL32(255, 210, 80, 255);
const ImU32 kChosen = IM_COL32(110, 190, 255, 255);
const ImVec4 kHorizontal(1.0f, 0.62f, 0.25f, 1.0f);  // gx and its two pixels
const ImVec4 kVertical(0.40f, 0.85f, 0.55f, 1.0f);    // gy and its two pixels

// One pixel's gradient, computed exactly as ic::HogCellHistograms computes it, so every
// number on these pages is one the features were made of.
struct Gradient {
    float left = 0.0f, right = 0.0f, above = 0.0f, below = 0.0f;
    float gx = 0.0f;
    float gy = 0.0f;
    float strength = 0.0f;
    float raw_angle = 0.0f;  // atan2 before folding into 0..180
    float angle = 0.0f;
    int bin = -1;  // -1: not counted (on the border, or no change at all)
    bool on_border = false;
};

Gradient GradientAt(const ic::Image& grey, int x, int y) {
    Gradient g;
    if (x < 1 || y < 1 || x + 1 >= grey.width || y + 1 >= grey.height) {
        g.on_border = true;
        return g;
    }
    const auto at = [&grey](int px, int py) {
        return static_cast<float>(grey.pixels[static_cast<std::size_t>(py) * grey.width + px]);
    };
    g.left = at(x - 1, y);
    g.right = at(x + 1, y);
    g.above = at(x, y - 1);
    g.below = at(x, y + 1);
    g.gx = g.right - g.left;
    g.gy = g.below - g.above;
    g.strength = std::sqrt(g.gx * g.gx + g.gy * g.gy);
    if (g.strength <= 0.0f) {
        return g;
    }
    g.raw_angle = std::atan2(g.gy, g.gx) / kRadiansPerDegree;
    g.angle = g.raw_angle < 0.0f ? g.raw_angle + 180.0f : g.raw_angle;
    if (g.angle >= 180.0f) {
        g.angle = 0.0f;
    }
    g.bin = std::min(static_cast<int>(g.angle / kDegreesPerBin), ic::kHogBins - 1);
    return g;
}

// The line an edge makes, at right angles to the gradient of the given direction.
void EdgeLine(ImDrawList* draw, ImVec2 centre, float half, float gradient_degrees, ImU32 colour,
              float thickness) {
    const float edge = (gradient_degrees + 90.0f) * kRadiansPerDegree;
    const ImVec2 along(std::cos(edge) * half, std::sin(edge) * half);
    draw->AddLine(ImVec2(centre.x - along.x, centre.y - along.y), ImVec2(centre.x + along.x, centre.y + along.y),
                  colour, thickness);
}

float BinCentre(int bin) {
    return (static_cast<float>(bin) + 0.5f) * kDegreesPerBin;
}

// An image drawn as a square button, so a press or a drag on it can pick a place.
// Returns its rectangle as x, y, width, height.
ImVec4 PickArea(const char* id, const Texture& texture, float side, float alpha) {
    const ImVec2 size = Fit(texture, side);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, size);
    if (texture.Valid()) {
        ImGui::GetWindowDrawList()->AddImage(static_cast<ImTextureID>(texture.Id()), origin,
                                             ImVec2(origin.x + size.x, origin.y + size.y), ImVec2(0, 0),
                                             ImVec2(1, 1), IM_COL32(255, 255, 255, static_cast<int>(alpha * 255.0f)));
    }
    ImGui::GetWindowDrawList()->AddRect(origin, ImVec2(origin.x + size.x, origin.y + size.y),
                                        ImGui::GetColorU32(ImGuiCol_Border));
    return ImVec4(origin.x, origin.y, size.x, size.y);
}

const ic::Text kEdgesText = {
    "HOG describes a shape by its edges. An edge is where brightness changes sharply, so at "
    "every pixel HOG takes two differences of its neighbours: right minus left (gx) and below "
    "minus above (gy). Press or drag on either picture to choose a pixel; everything below is "
    "worked out for it.",
    "HOG описує форму через краї. Край - це місце, де яскравість різко змінюється, тому в "
    "кожному пікселі HOG бере дві різниці сусідів: правий мінус лівий (gx) і нижній мінус "
    "верхній (gy). Натисніть або ведіть мишею по будь-якому із зображень, щоб обрати піксель; "
    "усе нижче пораховано саме для нього."};
const ic::Text kCellsText = {
    "One pixel says little, so the image is cut into cells of 8 x 8 pixels and each cell is "
    "summed up by 9 numbers, the bins: one per range of 20 degrees of direction. Every pixel "
    "of the cell adds its strength to the bin of its direction. Click a cell on the left.",
    "Один піксель мало що каже, тому зображення ріжеться на клітинки 8 x 8 пікселів, і кожна "
    "клітинка підсумовується 9 числами - кошиками: по одному на кожні 20 градусів напрямку. "
    "Кожен піксель клітинки додає свою силу в кошик свого напрямку. Клацніть клітинку ліворуч."};
const ic::Text kBlocksText = {
    "A bright photo has bigger differences than a dim one of the same shape. To make them "
    "equal, cells are taken in blocks of 2 x 2 and every block's 36 numbers are divided by "
    "the block's size, the square root of the sum of their squares. Click a block on the left.",
    "Яскраве фото має більші різниці, ніж тьмяне фото тієї самої форми. Щоб їх зрівняти, "
    "клітинки беруться блоками 2 x 2, і всі 36 чисел блоку діляться на його величину - корінь "
    "із суми їхніх квадратів. Клацніть блок ліворуч."};

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildHog() {
    hog_grey_ = ic::ToGrayscale(prepared_);
    hog_grey_texture_.Upload(hog_grey_);
    gradient_texture_.Upload(ic::GradientMagnitude(prepared_));
    hog_ = ic::ComputeHogCells(prepared_, spec_.size);
    hog_hover_bin_ = -1;
    // The same image at half its brightness, through the same HOG: the simple page shows
    // that the two results match.
    ic::Image dark = prepared_;
    for (std::uint8_t& value : dark.pixels) {
        value = static_cast<std::uint8_t>(value / 2);
    }
    hog_dark_texture_.Upload(dark);
    hog_dark_cells_ = ic::ComputeHogCells(dark, spec_.size);
    hog_dark_features_ = extractor_ ? extractor_->Transform(dark) : std::vector<float>{};

    // Start in the cell with the most edge and on its strongest pixel: on background every
    // number is zero, and the strongest pixel of the whole image can sit in the corner of
    // a cell the outline only touches.
    int best_cell_x = 0;
    int best_cell_y = 0;
    float best_total = -1.0f;
    for (int cy = 0; cy < hog_.cells_y; ++cy) {
        for (int cx = 0; cx < hog_.cells_x; ++cx) {
            float total = 0.0f;
            for (int bin = 0; bin < ic::kHogBins; ++bin) {
                total += hog_.At(cx, cy, bin);
            }
            if (total > best_total) {
                best_total = total;
                best_cell_x = cx;
                best_cell_y = cy;
            }
        }
    }
    int best_x = best_cell_x * ic::kHogCellSize;
    int best_y = best_cell_y * ic::kHogCellSize;
    float best = -1.0f;
    for (int y = best_cell_y * ic::kHogCellSize; y < (best_cell_y + 1) * ic::kHogCellSize; ++y) {
        for (int x = best_cell_x * ic::kHogCellSize; x < (best_cell_x + 1) * ic::kHogCellSize; ++x) {
            const float strength = GradientAt(hog_grey_, x, y).strength;
            if (strength > best) {
                best = strength;
                best_x = x;
                best_y = y;
            }
        }
    }
    SelectHogPixel(best_x, best_y);
}

void ExplainPanel::SelectHogPixel(int x, int y) {
    hog_pixel_x_ = std::clamp(x, 0, std::max(0, hog_grey_.width - 1));
    hog_pixel_y_ = std::clamp(y, 0, std::max(0, hog_grey_.height - 1));
    SelectHogCell(hog_pixel_x_ / ic::kHogCellSize, hog_pixel_y_ / ic::kHogCellSize);
}

void ExplainPanel::SelectHogCell(int cell_x, int cell_y) {
    hog_cell_x_ = std::clamp(cell_x, 0, std::max(0, hog_.cells_x - 1));
    hog_cell_y_ = std::clamp(cell_y, 0, std::max(0, hog_.cells_y - 1));
    // Of the blocks the cell belongs to, the one with the most edge, so the block page
    // goes on with the same place and shows real numbers.
    const int blocks = std::max(1, hog_.cells_x - 1);
    float best = -1.0f;
    for (int by = std::max(0, hog_cell_y_ - 1); by <= std::min(hog_cell_y_, blocks - 1); ++by) {
        for (int bx = std::max(0, hog_cell_x_ - 1); bx <= std::min(hog_cell_x_, blocks - 1); ++bx) {
            float squares = 0.0f;
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int cx = std::min(bx + quarter % 2, hog_.cells_x - 1);
                const int cy = std::min(by + quarter / 2, hog_.cells_y - 1);
                for (int bin = 0; bin < ic::kHogBins; ++bin) {
                    squares += hog_.At(cx, cy, bin) * hog_.At(cx, cy, bin);
                }
            }
            if (squares > best) {
                best = squares;
                hog_block_x_ = bx;
                hog_block_y_ = by;
            }
        }
    }
}

// --- HOG 1: the edge at one pixel ------------------------------------------------------------

void ExplainPanel::PageHogEdges() {
    Lead(kEdgesText);
    if (hog_grey_.width < 3 || hog_grey_.height < 3) {
        return;
    }
    if (prepared_.channels == 3) {
        Note({"HOG works on brightness alone, so a colour image is first made grey: "
              "grey = 0.299 x R + 0.587 x G + 0.114 x B.",
              "HOG працює лише з яскравістю, тож кольорове зображення спершу стає сірим: "
              "сірий = 0.299 x R + 0.587 x G + 0.114 x B."});
    }
    ImGui::Spacing();

    // Two pictures to pick from: the image itself and where its edges are.
    const float side = 200.0f;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto pickable = [&](const char* id, const Texture& texture, const char* caption) {
        ImGui::BeginGroup();
        const ImVec4 box = PickArea(id, texture, side, 1.0f);
        const float pixel = box.z / static_cast<float>(std::max(1, hog_grey_.width));
        if (ImGui::IsItemActive()) {
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            SelectHogPixel(static_cast<int>((mouse.x - box.x) / pixel), static_cast<int>((mouse.y - box.y) / pixel));
        }
        // The pixel in yellow, its 3 x 3 neighbourhood in a thin frame.
        const ImVec2 at(box.x + static_cast<float>(hog_pixel_x_) * pixel, box.y + static_cast<float>(hog_pixel_y_) * pixel);
        draw->AddRect(ImVec2(at.x - pixel, at.y - pixel), ImVec2(at.x + 2.0f * pixel, at.y + 2.0f * pixel),
                      IM_COL32(255, 210, 60, 150));
        draw->AddRect(at, ImVec2(at.x + pixel, at.y + pixel), IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + side);
        ImGui::TextDisabled("%s", caption);
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    };
    pickable("hog_image", hog_grey_texture_, L("the image (grey)", "зображення (сіре)"));
    ImGui::SameLine(0.0f, 16.0f);
    pickable("hog_strength", gradient_texture_,
             L("edge strength at every pixel: the brighter, the sharper the change",
               "сила краю в кожному пікселі: що світліше, то різкіша зміна"));

    const Gradient g = GradientAt(hog_grey_, hog_pixel_x_, hog_pixel_y_);

    // The neighbourhood as numbers, the two pairs that are subtracted in their colours.
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    ImGui::Text(L("Pixel %d, %d and its neighbours", "Піксель %d, %d і його сусіди"), hog_pixel_x_, hog_pixel_y_);
    ImGui::TextDisabled(L("brightness 0..255", "яскравість 0..255"));
    float around[9] = {};
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = hog_pixel_x_ + dx;
            const int y = hog_pixel_y_ + dy;
            const bool inside = x >= 0 && y >= 0 && x < hog_grey_.width && y < hog_grey_.height;
            around[(dy + 1) * 3 + dx + 1] =
                inside ? static_cast<float>(hog_grey_.pixels[static_cast<std::size_t>(y) * hog_grey_.width + x]) : 0.0f;
        }
    }
    const float cell = 56.0f;
    NumberGrid("hog_around", around, 3, 3, cell, 0.0f, 255.0f, false, "%.0f");
    const ImVec2 grid = ImGui::GetItemRectMin();
    const auto mark = [&](int column, int row, const ImVec4& colour) {
        const ImVec2 from(grid.x + static_cast<float>(column) * cell + 2.0f, grid.y + static_cast<float>(row) * cell + 2.0f);
        draw->AddRect(from, ImVec2(from.x + cell - 4.0f, from.y + cell - 4.0f), ImGui::GetColorU32(colour), 0.0f, 0, 3.0f);
    };
    mark(0, 1, kHorizontal);
    mark(2, 1, kHorizontal);
    mark(1, 0, kVertical);
    mark(1, 2, kVertical);
    draw->AddRect(ImVec2(grid.x + cell + 2.0f, grid.y + cell + 2.0f),
                  ImVec2(grid.x + 2.0f * cell - 2.0f, grid.y + 2.0f * cell - 2.0f), IM_COL32(255, 210, 60, 255), 0.0f, 0, 3.0f);
    ImGui::TextColored(kHorizontal, L("orange: left and right -> gx", "помаранчеві: ліворуч і праворуч -> gx"));
    ImGui::TextColored(kVertical, L("green: above and below -> gy", "зелені: згори і знизу -> gy"));
    ImGui::EndGroup();

    ImGui::Spacing();
    if (g.on_border) {
        Big(L("This pixel is on the border of the image", "Цей піксель на краю зображення"), kWarn);
        Note({"On one side it has no neighbour, so there is no difference to take: HOG skips the "
              "border pixels and they add nothing to any bin. Choose a pixel further in.",
              "З одного боку в нього немає сусіда, тож різницю взяти нема з чим: HOG пропускає "
              "крайні пікселі, і вони нічого не додають у кошики. Оберіть піксель ближче до середини."});
        return;
    }

    char text[256];
    std::snprintf(text, sizeof(text), L("gx = right - left = %.0f - %.0f = %.0f", "gx = правий - лівий = %.0f - %.0f = %.0f"),
                  g.right, g.left, g.gx);
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.3f);
    ImGui::TextColored(kHorizontal, "%s", text);
    std::snprintf(text, sizeof(text), L("gy = below - above = %.0f - %.0f = %.0f", "gy = нижній - верхній = %.0f - %.0f = %.0f"),
                  g.below, g.above, g.gy);
    ImGui::TextColored(kVertical, "%s", text);
    ImGui::PopFont();
    ImGui::Spacing();

    // A negative number is squared in brackets: -212^2 would read as -(212^2).
    const auto squared = [](float value) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), value < 0.0f ? "(%.0f)^2" : "%.0f^2", value);
        return std::string(buffer);
    };
    std::snprintf(text, sizeof(text), L("strength = sqrt(gx^2 + gy^2) = sqrt(%s + %s) = %.1f",
                                        "сила = sqrt(gx^2 + gy^2) = sqrt(%s + %s) = %.1f"),
                  squared(g.gx).c_str(), squared(g.gy).c_str(), g.strength);
    Formula(text);
    if (g.bin < 0) {
        Big(L("No change here: strength 0", "Тут немає зміни: сила 0"), kWarn);
        Note({"All four neighbours are equal, so there is no edge and no direction; the pixel adds "
              "nothing to its cell. Choose a pixel on the outline of the shape.",
              "Усі чотири сусіди однакові, тож краю й напрямку немає; піксель нічого не додає своїй "
              "клітинці. Оберіть піксель на контурі фігури."});
        return;
    }
    if (g.raw_angle < 0.0f) {
        std::snprintf(text, sizeof(text),
                      L("direction = atan2(gy, gx) = %.0f deg; negative, so + 180 = %.0f deg",
                        "напрямок = atan2(gy, gx) = %.0f град; від'ємний, тож + 180 = %.0f град"),
                      g.raw_angle, g.angle);
    } else {
        std::snprintf(text, sizeof(text), L("direction = atan2(gy, gx) = %.0f deg", "напрямок = atan2(gy, gx) = %.0f град"),
                      g.angle);
    }
    Formula(text);
    const int from = g.bin * static_cast<int>(kDegreesPerBin);
    std::snprintf(text, sizeof(text),
                  L("bin = %.0f / 20 = %.2f -> whole part %d -> bin %d of 9 (%d-%d deg)",
                    "кошик = %.0f / 20 = %.2f -> ціла частина %d -> кошик %d із 9 (%d-%d град)"),
                  g.angle, g.angle / kDegreesPerBin, g.bin, g.bin + 1, from, from + static_cast<int>(kDegreesPerBin));
    Formula(text);

    // The direction drawn: the gradient points to where it gets brighter, the edge runs
    // across it.
    const float box = 130.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(box, box));
    const ImVec2 centre(origin.x + box * 0.5f, origin.y + box * 0.5f);
    draw->AddRectFilled(origin, ImVec2(origin.x + box, origin.y + box), ImGui::GetColorU32(ImGuiCol_FrameBg), 6.0f);
    draw->AddCircle(centre, box * 0.42f, IM_COL32(120, 130, 160, 120), 48);
    const float radians = std::atan2(g.gy, g.gx);
    const ImVec2 tip(centre.x + std::cos(radians) * box * 0.40f, centre.y + std::sin(radians) * box * 0.40f);
    draw->AddLine(centre, tip, ImGui::GetColorU32(kAccent), 3.0f);
    const ImVec2 back(std::cos(radians) * 10.0f, std::sin(radians) * 10.0f);
    const ImVec2 side_(-back.y * 0.6f, back.x * 0.6f);
    draw->AddTriangleFilled(tip, ImVec2(tip.x - back.x + side_.x, tip.y - back.y + side_.y),
                            ImVec2(tip.x - back.x - side_.x, tip.y - back.y - side_.y), ImGui::GetColorU32(kAccent));
    EdgeLine(draw, centre, box * 0.42f, radians / kRadiansPerDegree, kEdgeLine, 3.0f);
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, 10.0f));
    ImGui::TextColored(kAccent, L("arrow: the gradient, towards brighter", "стрілка: градієнт, у бік світлішого"));
    ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.31f, 1.0f), L("yellow line: the edge itself, across the arrow",
                                                            "жовта лінія: сам край, упоперек стрілки"));
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", L("Directions are kept within 0-180 degrees: dark-to-bright and bright-to-dark across "
                                "the same line is one and the same edge, so they share a bin.",
                                "Напрямки зводяться до 0-180 градусів: перехід із темного в світле і зі світлого "
                                "в темне через ту саму лінію - це той самий край, тож у них один кошик."));
    ImGui::TextDisabled("%s", L("Image coordinates grow downwards, so positive gy means brighter below.",
                                "Координати зображення ростуть донизу, тож додатний gy означає, що знизу світліше."));
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
}

// --- HOG 2: one cell's nine bins --------------------------------------------------------------

void ExplainPanel::PageHogCells() {
    Lead(kCellsText);
    if (hog_.histograms.empty()) {
        return;
    }
    ImDrawList* draw = ImGui::GetWindowDrawList();

    // Every cell with its bins drawn as edge lines; a click picks the cell.
    float strongest = 0.0f;
    for (float value : hog_.histograms) {
        strongest = std::max(strongest, value);
    }
    ImGui::BeginGroup();
    const ImVec4 box = PickArea("hog_cells", hog_grey_texture_, 250.0f, 0.35f);
    const float cell = box.z / static_cast<float>(std::max(1, hog_.cells_x));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        SelectHogCell(static_cast<int>((mouse.x - box.x) / cell), static_cast<int>((mouse.y - box.y) / cell));
    }
    for (int cy = 0; cy < hog_.cells_y; ++cy) {
        for (int cx = 0; cx < hog_.cells_x; ++cx) {
            const ImVec2 corner(box.x + static_cast<float>(cx) * cell, box.y + static_cast<float>(cy) * cell);
            const bool chosen = cx == hog_cell_x_ && cy == hog_cell_y_;
            draw->AddRect(corner, ImVec2(corner.x + cell, corner.y + cell),
                          chosen ? kChosen : IM_COL32(120, 140, 200, 90), 0.0f, 0, chosen ? 3.0f : 1.0f);
            const ImVec2 centre(corner.x + cell * 0.5f, corner.y + cell * 0.5f);
            for (int bin = 0; bin < ic::kHogBins; ++bin) {
                const float share = strongest > 0.0f ? hog_.At(cx, cy, bin) / strongest : 0.0f;
                if (share >= 0.02f) {
                    EdgeLine(draw, centre, cell * 0.46f * share, BinCentre(bin),
                             ImGui::GetColorU32(ImVec4(1.0f, 0.85f, 0.35f, 0.35f + 0.65f * share)), 2.0f);
                }
            }
        }
    }
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + box.z);
    ImGui::TextDisabled("%s", L("every cell: its 9 bins as lines, along the edge; the longer, the stronger",
                                "кожна клітинка: її 9 кошиків рисками вздовж краю; що довша, то сильніша"));
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    // The chosen cell pixel by pixel: each pixel's edge as a line, the pixels of the bin
    // under the mouse framed.
    const int x0 = hog_cell_x_ * ic::kHogCellSize;
    const int y0 = hog_cell_y_ * ic::kHogCellSize;
    float sums[ic::kHogBins] = {};
    int counts[ic::kHogBins] = {};
    float cell_strongest = 0.0f;
    int skipped = 0;
    for (int y = y0; y < y0 + ic::kHogCellSize && y < hog_grey_.height; ++y) {
        for (int x = x0; x < x0 + ic::kHogCellSize && x < hog_grey_.width; ++x) {
            const Gradient g = GradientAt(hog_grey_, x, y);
            if (g.on_border) {
                ++skipped;
            }
            if (g.bin >= 0) {
                sums[g.bin] += g.strength;
                counts[g.bin] += 1;
                cell_strongest = std::max(cell_strongest, g.strength);
            }
        }
    }

    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    ImGui::Text(L("Cell %d, %d: pixels %d..%d across, %d..%d down", "Клітинка %d, %d: пікселі %d..%d по горизонталі, %d..%d по вертикалі"),
                hog_cell_x_, hog_cell_y_, x0, x0 + ic::kHogCellSize - 1, y0, y0 + ic::kHogCellSize - 1);
    const float dot = 30.0f;
    const ImVec2 grid = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("hog_cell_pixels", ImVec2(dot * ic::kHogCellSize, dot * ic::kHogCellSize));
    const bool grid_hovered = ImGui::IsItemHovered();
    int hovered_pixel_bin = -1;
    for (int dy = 0; dy < ic::kHogCellSize; ++dy) {
        for (int dx = 0; dx < ic::kHogCellSize; ++dx) {
            const int x = x0 + dx;
            const int y = y0 + dy;
            if (x >= hog_grey_.width || y >= hog_grey_.height) {
                continue;
            }
            const float brightness =
                static_cast<float>(hog_grey_.pixels[static_cast<std::size_t>(y) * hog_grey_.width + x]) / 255.0f;
            const ImVec2 from(grid.x + static_cast<float>(dx) * dot, grid.y + static_cast<float>(dy) * dot);
            const ImVec2 to(from.x + dot, from.y + dot);
            draw->AddRectFilled(from, to, ImGui::GetColorU32(ImVec4(brightness * 0.55f, brightness * 0.55f, brightness * 0.6f, 1.0f)));
            draw->AddRect(from, to, IM_COL32(70, 80, 110, 160));
            const Gradient g = GradientAt(hog_grey_, x, y);
            if (g.bin >= 0 && cell_strongest > 0.0f) {
                EdgeLine(draw, ImVec2(from.x + dot * 0.5f, from.y + dot * 0.5f), dot * 0.45f * std::max(0.25f, g.strength / cell_strongest),
                         g.angle, kEdgeLine, 2.0f);
                if (g.bin == hog_hover_bin_) {
                    draw->AddRect(ImVec2(from.x + 1.0f, from.y + 1.0f), ImVec2(to.x - 1.0f, to.y - 1.0f), kChosen, 0.0f, 0, 2.5f);
                }
            } else if (g.on_border) {
                draw->AddLine(from, to, IM_COL32(200, 90, 90, 120));
            }
            if (grid_hovered && ImGui::IsMouseHoveringRect(from, to)) {
                hovered_pixel_bin = g.bin;
                if (g.on_border) {
                    ImGui::SetTooltip(L("pixel %d, %d: on the border, skipped", "піксель %d, %d: на краю, пропущено"), x, y);
                } else if (g.bin < 0) {
                    ImGui::SetTooltip(L("pixel %d, %d: no change, adds nothing", "піксель %d, %d: зміни немає, нічого не додає"), x, y);
                } else {
                    ImGui::SetTooltip(L("pixel %d, %d\ngx %.0f, gy %.0f\nstrength %.1f, direction %.0f deg\n-> bin %d",
                                        "піксель %d, %d\ngx %.0f, gy %.0f\nсила %.1f, напрямок %.0f град\n-> кошик %d"),
                                      x, y, g.gx, g.gy, g.strength, g.angle, g.bin + 1);
                }
            }
        }
    }
    ImGui::TextDisabled("%s", L("each square one pixel; the line is its edge, longer = stronger",
                                "кожен квадрат - піксель; риска - його край, довша = сильніший"));
    if (skipped > 0) {
        ImGui::TextColored(kWarn, L("%d pixels on the image border are skipped (crossed)", "%d пікселів на краю зображення пропущено (перекреслені)"),
                           skipped);
    }
    ImGui::EndGroup();

    // The nine bins, labelled.
    ImGui::Spacing();
    Formula(L("bin k = sum of the strengths of the cell's pixels whose direction is in range k",
              "кошик k = сума сил тих пікселів клітинки, чий напрямок у діапазоні k"));
    const float bar_width = 68.0f;
    const float height = 120.0f;
    const ImVec2 chart = ImGui::GetCursorScreenPos();
    const float label_height = ImGui::GetTextLineHeightWithSpacing() * 3.0f + 26.0f;
    ImGui::InvisibleButton("hog_bins", ImVec2(bar_width * ic::kHogBins, height + label_height));
    const bool chart_hovered = ImGui::IsItemHovered();
    int hovered_bar = -1;
    const float tallest = std::max(1e-6f, *std::max_element(sums, sums + ic::kHogBins));
    for (int bin = 0; bin < ic::kHogBins; ++bin) {
        const float left = chart.x + static_cast<float>(bin) * bar_width;
        const float top = chart.y + height * (1.0f - sums[bin] / tallest);
        const bool lit = bin == hog_hover_bin_ || bin == hovered_pixel_bin;
        if (chart_hovered && ImGui::IsMouseHoveringRect(ImVec2(left, chart.y), ImVec2(left + bar_width, chart.y + height + label_height))) {
            hovered_bar = bin;
        }
        draw->AddRectFilled(ImVec2(left + 6.0f, chart.y), ImVec2(left + bar_width - 6.0f, chart.y + height),
                            ImGui::GetColorU32(ImGuiCol_FrameBg));
        draw->AddRectFilled(ImVec2(left + 6.0f, top), ImVec2(left + bar_width - 6.0f, chart.y + height),
                            lit ? kChosen : IM_COL32(230, 190, 90, 220));
        char value[32];
        std::snprintf(value, sizeof(value), "%.0f", sums[bin]);
        const float value_width = ImGui::CalcTextSize(value).x;
        draw->AddText(ImVec2(left + (bar_width - value_width) * 0.5f, std::max(chart.y, top - ImGui::GetTextLineHeight())),
                      ImGui::GetColorU32(ImGuiCol_Text), value);
        // Under each bar: its number, a line of its direction, its range and how many
        // pixels fell in.
        float y = chart.y + height + 4.0f;
        char label[64];
        std::snprintf(label, sizeof(label), "%d", bin + 1);
        draw->AddText(ImVec2(left + (bar_width - ImGui::CalcTextSize(label).x) * 0.5f, y), ImGui::GetColorU32(kAccent), label);
        y += ImGui::GetTextLineHeightWithSpacing();
        EdgeLine(draw, ImVec2(left + bar_width * 0.5f, y + 10.0f), 10.0f, BinCentre(bin), kEdgeLine, 2.0f);
        y += 24.0f;
        const int from = bin * static_cast<int>(kDegreesPerBin);
        std::snprintf(label, sizeof(label), "%d-%d", from, from + static_cast<int>(kDegreesPerBin));
        draw->AddText(ImVec2(left + (bar_width - ImGui::CalcTextSize(label).x) * 0.5f, y), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
        y += ImGui::GetTextLineHeightWithSpacing();
        std::snprintf(label, sizeof(label), L("%d px", "%d пікс."), counts[bin]);
        draw->AddText(ImVec2(left + (bar_width - ImGui::CalcTextSize(label).x) * 0.5f, y), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
    }
    hog_hover_bin_ = hovered_bar;
    if (hovered_bar >= 0) {
        ImGui::SetTooltip(L("bin %d: %d pixels, strengths summed to %.1f",
                            "кошик %d: %d пікселів, сума сил %.1f"),
                          hovered_bar + 1, counts[hovered_bar], sums[hovered_bar]);
    }
    Note({"Bar: the bin's sum; under it: its number, the edge it stands for, degrees and pixels in it. "
          "Hover a bar to see its pixels framed above.",
          "Стовпчик - сума кошика; під ним: номер, край, який він означає, градуси й кількість "
          "пікселів. Наведіть на стовпчик - його пікселі обведуться вгорі."});
    char text[256];
    std::snprintf(text, sizeof(text), L("%d x %d cells x 9 bins = %d numbers so far", "%d x %d клітинок x 9 кошиків = %d чисел поки що"),
                  hog_.cells_x, hog_.cells_y, hog_.cells_x * hog_.cells_y * ic::kHogBins);
    Fact(L("The whole image:", "Усе зображення:"), text);
}

// --- HOG 3: blocks and their normalisation ----------------------------------------------------

void ExplainPanel::PageHogBlocks() {
    Lead(kBlocksText);
    const int cells = hog_.cells_x;
    const int blocks = std::max(1, cells - 1);
    if (hog_.histograms.empty() || features_.size() < static_cast<std::size_t>(blocks * blocks * 4 * ic::kHogBins)) {
        return;
    }
    ImDrawList* draw = ImGui::GetWindowDrawList();

    // The image with its cells; the chosen block framed and its cells numbered as in the
    // table, a click moves the block to the nearest place.
    ImGui::BeginGroup();
    const ImVec4 box = PickArea("hog_blocks", hog_grey_texture_, 220.0f, 0.55f);
    const float cell = box.z / static_cast<float>(std::max(1, cells));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        // A block is centred on the corner between its four cells.
        hog_block_x_ = std::clamp(static_cast<int>(std::lround((mouse.x - box.x) / cell - 1.0f)), 0, blocks - 1);
        hog_block_y_ = std::clamp(static_cast<int>(std::lround((mouse.y - box.y) / cell - 1.0f)), 0, blocks - 1);
    }
    for (int cy = 0; cy < cells; ++cy) {
        for (int cx = 0; cx < cells; ++cx) {
            const ImVec2 corner(box.x + static_cast<float>(cx) * cell, box.y + static_cast<float>(cy) * cell);
            draw->AddRect(corner, ImVec2(corner.x + cell, corner.y + cell), IM_COL32(120, 140, 200, 90));
        }
    }
    const ImVec2 block_from(box.x + static_cast<float>(hog_block_x_) * cell, box.y + static_cast<float>(hog_block_y_) * cell);
    draw->AddRectFilled(block_from, ImVec2(block_from.x + 2.0f * cell, block_from.y + 2.0f * cell), IM_COL32(110, 190, 255, 40));
    draw->AddRect(block_from, ImVec2(block_from.x + 2.0f * cell, block_from.y + 2.0f * cell), kChosen, 0.0f, 0, 3.0f);
    for (int quarter = 0; quarter < 4; ++quarter) {
        char number[8];
        std::snprintf(number, sizeof(number), "%d", quarter + 1);
        draw->AddText(ImVec2(block_from.x + static_cast<float>(quarter % 2) * cell + 5.0f,
                             block_from.y + static_cast<float>(quarter / 2) * cell + 3.0f),
                      kChosen, number);
    }
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + box.z);
    ImGui::TextDisabled(L("block %d, %d of %d x %d; it moves by one cell, so blocks overlap",
                          "блок %d, %d із %d x %d; зсувається на одну клітинку, тож блоки перекриваються"),
                        hog_block_x_, hog_block_y_, blocks, blocks);
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    // The block's 36 numbers before and after, a row per cell.
    float before[4][ic::kHogBins] = {};
    float squares = 0.0f;
    for (int quarter = 0; quarter < 4; ++quarter) {
        const int cx = std::min(hog_block_x_ + quarter % 2, cells - 1);
        const int cy = std::min(hog_block_y_ + quarter / 2, cells - 1);
        for (int bin = 0; bin < ic::kHogBins; ++bin) {
            before[quarter][bin] = hog_.At(cx, cy, bin);
            squares += before[quarter][bin] * before[quarter][bin];
        }
    }
    const float size = std::sqrt(squares) + 1e-6f;
    const std::size_t offset = static_cast<std::size_t>(hog_block_y_ * blocks + hog_block_x_) * 4 * ic::kHogBins;
    const float* after = features_.data() + offset;
    float largest_before = 1e-6f;
    float largest_after = 1e-6f;
    for (int i = 0; i < 4 * ic::kHogBins; ++i) {
        largest_before = std::max(largest_before, before[i / ic::kHogBins][i % ic::kHogBins]);
        largest_after = std::max(largest_after, after[i]);
    }

    const float number_cell = 46.0f;
    const auto rows = [&](const char* id, const float* values, float high, const char* format) {
        for (int quarter = 0; quarter < 4; ++quarter) {
            const int cx = std::min(hog_block_x_ + quarter % 2, cells - 1);
            const int cy = std::min(hog_block_y_ + quarter / 2, cells - 1);
            const float y = ImGui::GetCursorPosY();
            ImGui::SetCursorPosY(y + (number_cell - ImGui::GetTextLineHeight()) * 0.5f);
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kChosen), L("%d: cell %d, %d", "%d: клітинка %d, %d"), quarter + 1, cx, cy);
            // Measured from the start of the enclosing group, so both tables line up.
            ImGui::SameLine(150.0f);
            ImGui::SetCursorPosY(y);
            ImGui::PushID(quarter);
            NumberGrid(id, values + quarter * ic::kHogBins, ic::kHogBins, 1, number_cell, 0.0f, high, false, format);
            ImGui::PopID();
        }
    };

    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    ImGui::Text("%s", L("Before: the 4 cells' bins, 9 each (bins 1..9 left to right)",
                        "До: кошики 4 клітинок, по 9 (кошики 1..9 зліва направо)"));
    rows("hog_before", &before[0][0], largest_before, "%.0f");
    ImGui::EndGroup();

    ImGui::Spacing();
    char text[256];
    std::snprintf(text, sizeof(text), L("block size = sqrt(sum of the 36 squares) + 0.000001\n           = sqrt(%.0f) = %.1f",
                                        "величина блоку = sqrt(сума 36 квадратів) + 0.000001\n               = sqrt(%.0f) = %.1f"),
                  squares, size);
    Formula(text);
    Note({"The tiny 0.000001 is there for an empty block: all its numbers are 0, and without it the "
          "division would be 0 / 0.",
          "Крихітне 0.000001 - для порожнього блоку: усі його числа 0, і без нього ділення було б 0 / 0."});
    int top_quarter = 0;
    int top_bin = 0;
    for (int i = 0; i < 4 * ic::kHogBins; ++i) {
        if (before[i / ic::kHogBins][i % ic::kHogBins] > before[top_quarter][top_bin]) {
            top_quarter = i / ic::kHogBins;
            top_bin = i % ic::kHogBins;
        }
    }
    std::snprintf(text, sizeof(text), L("each number / %.1f; e.g. the largest: %.0f / %.1f = %.3f",
                                        "кожне число / %.1f; наприклад, найбільше: %.0f / %.1f = %.3f"),
                  size, before[top_quarter][top_bin], size, before[top_quarter][top_bin] / size);
    Formula(text);

    ImGui::Text("%s", L("After: the same 36 numbers, divided", "Після: ті самі 36 чисел, поділені"));
    rows("hog_after", after, largest_after, "%.2f");
    std::snprintf(text, sizeof(text), L("These are numbers %zu-%zu of the feature list.", "Це числа %zu-%zu списку ознак."),
                  offset + 1, offset + 4 * ic::kHogBins);
    ImGui::TextDisabled("%s", text);

    // Why divide: a picture half as bright, checked on this block's largest number.
    ImGui::Spacing();
    ImGui::Text("%s", L("Why divide: if this photo were twice as dark,", "Навіщо ділити: якби це фото було вдвічі темнішим,"));
    ImGui::BulletText(L("every difference and strength would halve: %.0f -> %.0f",
                        "кожна різниця і сила зменшилась би вдвічі: %.0f -> %.0f"),
                      before[top_quarter][top_bin], before[top_quarter][top_bin] * 0.5f);
    ImGui::BulletText(L("and so would the block's size: %.1f -> %.1f", "і величина блоку теж: %.1f -> %.1f"), size, size * 0.5f);
    ImGui::BulletText(L("so after dividing the number is the same: %.3f -> %.3f",
                        "тож після ділення число те саме: %.3f -> %.3f"),
                      before[top_quarter][top_bin] / size, before[top_quarter][top_bin] * 0.5f / (size * 0.5f));
    ImGui::TextColored(kGood, "%s", L("The shape counts, not how bright the photo is.", "Важить форма, а не яскравість фото."));

    // Overlap: the inner cells are counted in several blocks, each time divided by a
    // different block's size.
    const int cx = std::min(hog_block_x_ + 1, cells - 1);
    const int cy = std::min(hog_block_y_ + 1, cells - 1);
    const int across = std::min(cx, blocks - 1) - std::max(cx - 1, 0) + 1;
    const int down = std::min(cy, blocks - 1) - std::max(cy - 1, 0) + 1;
    ImGui::Spacing();
    const int shared = across * down;
    if (HelpLanguage() == ic::Language::kUkrainian) {
        // Ukrainian counts take three forms: 1 блок, 2-4 блоки, 5 блоків.
        const bool few = shared % 10 >= 2 && shared % 10 <= 4 && (shared % 100 < 12 || shared % 100 > 14);
        const bool one = shared % 10 == 1 && shared % 100 != 11;
        std::snprintf(text, sizeof(text),
                      "Клітинка 4 цього блоку (%d, %d) входить у %d %s, тож її 9 кошиків трапляються в списку %d %s, "
                      "щоразу поділені на величину іншого блоку. Тому %d клітинок дають %d x %d блоків x 36 = %zu чисел.",
                      cx, cy, shared, one ? "блок" : few ? "блоки" : "блоків", shared, one ? "раз" : few ? "рази" : "разів",
                      cells * cells, blocks, blocks, features_.size());
    } else {
        std::snprintf(text, sizeof(text),
                      "Cell 4 of this block (%d, %d) is in %d block%s, so its 9 bins appear %d time%s in the list, "
                      "each time divided by a different block's size. That is why %d cells give %d x %d blocks x 36 = %zu numbers.",
                      cx, cy, shared, shared == 1 ? "" : "s", shared, shared == 1 ? "" : "s", cells * cells, blocks, blocks,
                      features_.size());
    }
    Note({text, text});
}

// --- The list: 324 numbers in nine blocks ---------------------------------------------------

void ExplainPanel::DrawHogList() {
    const int cells = hog_.cells_x;
    const int blocks = std::max(1, cells - 1);
    const std::size_t per_block = 4 * ic::kHogBins;
    if (features_.size() < per_block * static_cast<std::size_t>(blocks * blocks)) {
        return;
    }
    char text[256];
    std::snprintf(text, sizeof(text), L("%d x %d blocks x 4 cells x 9 bins = %zu numbers", "%d x %d блоків x 4 клітинки x 9 кошиків = %zu чисел"),
                  blocks, blocks, features_.size());
    Formula(text);

    // Every number as a bar, block after block in the order they are listed; the block
    // followed on the HOG pages in blue, a click picks another.
    const float width = std::max(360.0f, ImGui::GetContentRegionAvail().x - 10.0f);
    const float height = 90.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("hog_list", ImVec2(width, height + ImGui::GetTextLineHeightWithSpacing()));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float bar = width / static_cast<float>(features_.size());
    const int chosen = hog_block_y_ * blocks + hog_block_x_;
    float largest = 1e-6f;
    for (float value : features_) {
        largest = std::max(largest, value);
    }
    for (int block = 0; block < blocks * blocks; ++block) {
        const float left = origin.x + static_cast<float>(block) * static_cast<float>(per_block) * bar;
        const float right = left + static_cast<float>(per_block) * bar;
        draw->AddRectFilled(ImVec2(left, origin.y), ImVec2(right, origin.y + height),
                            block == chosen ? IM_COL32(110, 190, 255, 45)
                                            : (block % 2 == 0 ? IM_COL32(60, 66, 90, 120) : IM_COL32(45, 50, 70, 120)));
        char label[32];
        std::snprintf(label, sizeof(label), "%d,%d", block % blocks, block / blocks);
        draw->AddText(ImVec2(left + 3.0f, origin.y + height + 2.0f),
                      block == chosen ? kChosen : ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
    }
    for (std::size_t i = 0; i < features_.size(); ++i) {
        const float x = origin.x + static_cast<float>(i) * bar;
        const float top = origin.y + height * (1.0f - std::clamp(features_[i] / largest, 0.0f, 1.0f));
        const bool in_chosen = static_cast<int>(i / per_block) == chosen;
        draw->AddRectFilled(ImVec2(x, top), ImVec2(x + std::max(1.0f, bar - 0.5f), origin.y + height),
                            in_chosen ? kChosen : IM_COL32(230, 190, 90, 220));
    }
    if (ImGui::IsItemHovered()) {
        const auto i = std::min(features_.size() - 1,
                                static_cast<std::size_t>(std::max(0.0f, (ImGui::GetIO().MousePos.x - origin.x) / bar)));
        ImGui::SetTooltip("x%zu = %.3f\n%s", i + 1, features_[i], LocalFeature(ic::FeatureKind::kHog, i, spec_).c_str());
        if (ImGui::IsItemClicked()) {
            const int block = static_cast<int>(i / per_block);
            hog_block_x_ = block % blocks;
            hog_block_y_ = block / blocks;
        }
    }
    Note({"Each bar is one number, in list order; under them, which block (x, y) they come from. "
          "Blue: the block from step HOG 3; click to choose another, hover to read a number.",
          "Кожен стовпчик - одне число, у порядку списку; під ними - з якого блоку (x, y). "
          "Синім - блок із кроку HOG 3; клацніть, щоб обрати інший, наведіть, щоб прочитати число."});
}

}  // namespace gui
