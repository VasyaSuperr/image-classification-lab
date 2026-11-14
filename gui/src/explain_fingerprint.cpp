// What each kind of features keeps of an image, drawn so it can be compared by eye: the
// picture itself for raw pixels, strokes per cell for HOG, bars for the colour histogram,
// the blurred image built back from the amounts for PCA. The classifiers compare these,
// not the pictures, and the pages show them side by side.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/features.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>

namespace gui {

using namespace widgets;

namespace {

constexpr float kRadiansPerDegree = 3.14159265f / 180.0f;
constexpr int kRanges = 32;  // the colour histogram's ranges per channel

ImU32 Colour(const ImVec4& colour, float alpha) {
    return ImGui::GetColorU32(ImVec4(colour.x, colour.y, colour.z, alpha));
}

// HOG strokes: in every cell, one line per direction bin, as long and as bright as that
// direction is strong. A line runs along the edge, at right angles to the gradient.
void HogStrokes(const char* id, const std::vector<float>& cells, int count, float side, const ImVec4& colour, const Texture* under) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(side, side));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + side, origin.y + side), IM_COL32(18, 20, 28, 255));
    if (under != nullptr && under->Valid()) {
        // The picture faintly underneath, so each stroke can be matched to its place.
        draw->AddImage(static_cast<ImTextureID>(under->Id()), origin, ImVec2(origin.x + side, origin.y + side), ImVec2(0, 0), ImVec2(1, 1),
                       IM_COL32(255, 255, 255, 55));
    }
    if (cells.empty() || count <= 0) {
        return;
    }
    const float largest = std::max(1e-6f, *std::max_element(cells.begin(), cells.end()));
    const float cell = side / static_cast<float>(count);
    for (int y = 0; y < count; ++y) {
        for (int x = 0; x < count; ++x) {
            const ImVec2 centre(origin.x + (static_cast<float>(x) + 0.5f) * cell, origin.y + (static_cast<float>(y) + 0.5f) * cell);
            for (int bin = 0; bin < ic::kHogBins; ++bin) {
                const float strength = cells[static_cast<std::size_t>((y * count + x) * ic::kHogBins + bin)] / largest;
                if (strength < 0.08f) {
                    continue;
                }
                const float edge = ((static_cast<float>(bin) + 0.5f) * 180.0f / ic::kHogBins + 90.0f) * kRadiansPerDegree;
                const float half = cell * 0.46f * std::min(1.0f, 0.35f + strength);
                const ImVec2 along(std::cos(edge) * half, std::sin(edge) * half);
                draw->AddLine(ImVec2(centre.x - along.x, centre.y - along.y), ImVec2(centre.x + along.x, centre.y + along.y),
                              Colour(colour, std::min(1.0f, 0.15f + strength)), 1.0f + 2.0f * strength);
            }
        }
    }
    for (int i = 1; i < count; ++i) {
        const float at = static_cast<float>(i) * cell;
        draw->AddLine(ImVec2(origin.x + at, origin.y), ImVec2(origin.x + at, origin.y + side), IM_COL32(60, 64, 80, 120));
        draw->AddLine(ImVec2(origin.x, origin.y + at), ImVec2(origin.x + side, origin.y + at), IM_COL32(60, 64, 80, 120));
    }
}

// Bars for a list of numbers, one or two series in the same frame: the second drawn as
// an outline over the first, so where they differ shows at a glance. Signed values grow
// from a middle line.
void Bars(const char* id, const std::vector<float>& first, const std::vector<float>* second, ImVec2 size, const ImVec4& first_colour,
          const ImVec4& second_colour, bool sqrt_scale) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, size);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + size.x, origin.y + size.y), IM_COL32(18, 20, 28, 255));
    if (first.empty()) {
        return;
    }
    const auto shape = [&](float v) { return sqrt_scale ? std::copysign(std::sqrt(std::abs(v)), v) : v; };
    float largest = 1e-6f;
    bool signed_values = false;
    for (const std::vector<float>* series : {&first, second}) {
        if (series == nullptr) {
            continue;
        }
        for (float v : *series) {
            largest = std::max(largest, std::abs(shape(v)));
            signed_values = signed_values || v < 0.0f;
        }
    }
    const float base = signed_values ? origin.y + size.y * 0.5f : origin.y + size.y - 1.0f;
    const float reach = signed_values ? size.y * 0.48f : size.y - 4.0f;
    const float bar = size.x / static_cast<float>(first.size());
    if (signed_values) {
        draw->AddLine(ImVec2(origin.x, base), ImVec2(origin.x + size.x, base), IM_COL32(90, 95, 115, 200));
    }
    for (std::size_t i = 0; i < first.size(); ++i) {
        const float left = origin.x + static_cast<float>(i) * bar;
        const float top = base - shape(first[i]) / largest * reach;
        draw->AddRectFilled(ImVec2(left + 0.5f, std::min(top, base)), ImVec2(left + std::max(1.0f, bar - 0.5f), std::max(top, base)),
                            Colour(first_colour, 0.85f));
        if (second != nullptr && i < second->size()) {
            const float other = base - shape((*second)[i]) / largest * reach;
            draw->AddRect(ImVec2(left, std::min(other, base)), ImVec2(left + std::max(1.0f, bar), std::max(other, base)),
                          Colour(second_colour, 1.0f), 0.0f, 0, 1.5f);
        }
    }
}

}  // namespace

const char* ExplainPanel::FingerprintName() const {
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kHog:
            return L("the edge map (HOG)", "карта країв (HOG)");
        case ic::FeatureKind::kColorHistogram:
            return L("the brightness count (histogram)", "підрахунок яскравостей (гістограма)");
        case ic::FeatureKind::kPca:
            return L("32 pattern amounts (PCA)", "32 кількості шаблонів (PCA)");
        case ic::FeatureKind::kRawPixels:
            break;
    }
    return L("the pixels", "пікселі");
}

const char* ExplainPanel::FingerprintSentence() const {
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kHog:
            return L("The picture is cut into 8x8 squares, and for each square only one thing is written down: which way "
                     "its strokes run and how strong they are. The strokes below show exactly that. Brightness and colour "
                     "are forgotten, only the shape is left.",
                     "Картинку ділять на квадрати 8x8 і для кожного квадрата записують лише одне: у який бік ідуть його "
                     "риски і наскільки вони сильні. Рисочки нижче показують саме це. Яскравість і колір забуваються, "
                     "лишається тільки форма.");
        case ic::FeatureKind::kColorHistogram:
            return L("The model counts how many dots of each brightness there are, from black on the left to white on the "
                     "right: one bar per brightness. Where the dots were in the picture is forgotten completely.",
                     "Модель рахує, скільки крапок кожної яскравості є на картинці, від чорної ліворуч до білої праворуч: "
                     "по стовпчику на яскравість. Де саме крапки були на картинці - забувається повністю.");
        case ic::FeatureKind::kPca:
            return L("In training, the model found 32 typical \"patterns\" that pictures are made of. Any picture is "
                     "written down as 32 numbers: how much of each pattern it has (the bars). From these 32 numbers a "
                     "blurred copy of the picture can be put back together, shown above them: this is all the model sees.",
                     "Під час навчання модель знайшла 32 типові «шаблони», з яких складаються картинки. Будь-яку картинку "
                     "записують 32 числами: скільки в ній кожного шаблону (стовпчики). З цих 32 чисел можна зібрати "
                     "розмиту копію картинки, вона над ними: це все, що бачить модель.");
        case ic::FeatureKind::kRawPixels:
            break;
    }
    return L("Every dot of the picture is written down as its brightness.", "Кожну крапку картинки записують як її яскравість.");
}

const char* ExplainPanel::FingerprintNumber() const {
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kHog:
            return L("stroke strength", "сила риски");
        case ic::FeatureKind::kColorHistogram:
            return L("share of dots", "частка крапок");
        case ic::FeatureKind::kPca:
            return L("amount of pattern", "кількість шаблону");
        case ic::FeatureKind::kRawPixels:
            break;
    }
    return L("brightness", "яскравість");
}

void ExplainPanel::DrawFingerprint(const char* id, const std::vector<float>& features, const Texture* rebuilt, float side,
                                   const ImVec4& colour, const Texture* picture) {
    ImGui::PushID(id);
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kHog:
            HogStrokes("hog", ic::HogFeaturesPerCell(features, spec_.size), std::max(1, spec_.size / ic::kHogCellSize), side, colour, picture);
            break;
        case ic::FeatureKind::kColorHistogram: {
            Bars("histogram", features, nullptr, ImVec2(side, side * 0.6f), colour, colour, true);
            // Which end is which, under the bars.
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const char* white = L("white", "біле");
            ImGui::GetWindowDrawList()->AddText(at, ImGui::GetColorU32(ImGuiCol_TextDisabled), L("black", "чорне"));
            ImGui::GetWindowDrawList()->AddText(ImVec2(at.x + side - ImGui::CalcTextSize(white).x, at.y),
                                                ImGui::GetColorU32(ImGuiCol_TextDisabled), white);
            ImGui::Dummy(ImVec2(side, ImGui::GetTextLineHeight()));
            break;
        }
        case ic::FeatureKind::kPca:
            if (rebuilt != nullptr && rebuilt->Valid()) {
                Picture("rebuilt", *rebuilt, ic::Image{}, side * 0.72f);
            }
            Bars("amounts", features, nullptr, ImVec2(side, side * 0.4f), colour, colour, false);
            break;
        case ic::FeatureKind::kRawPixels:
            break;
    }
    ImGui::PopID();
}

void ExplainPanel::DrawFingerprintDifference(const char* id, const std::vector<float>& yours, const std::vector<float>& theirs, float side,
                                             const ImVec4& your_colour, const ImVec4& their_colour) {
    ImGui::PushID(id);
    switch (kind_.value_or(ic::FeatureKind::kRawPixels)) {
        case ic::FeatureKind::kHog: {
            // Strokes of how much each direction differs, in red.
            std::vector<float> a = ic::HogFeaturesPerCell(yours, spec_.size);
            const std::vector<float> b = ic::HogFeaturesPerCell(theirs, spec_.size);
            for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
                a[i] = std::abs(a[i] - b[i]);
            }
            HogStrokes("difference", a, std::max(1, spec_.size / ic::kHogCellSize), side, kBad, nullptr);
            break;
        }
        case ic::FeatureKind::kColorHistogram:
            Bars("both", yours, &theirs, ImVec2(side, side * 0.6f), your_colour, their_colour, true);
            break;
        case ic::FeatureKind::kPca:
            Bars("both", yours, &theirs, ImVec2(side, side * 0.6f), your_colour, their_colour, false);
            break;
        case ic::FeatureKind::kRawPixels:
            break;
    }
    ImGui::PopID();
}

}  // namespace gui
