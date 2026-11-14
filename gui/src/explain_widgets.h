#pragma once

#include "help.h"
#include "texture.h"

#include "ic/classifier.h"
#include "ic/explain.h"
#include "ic/image.h"
#include "ic/reference.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

namespace gui::widgets {

// Small pieces the explanation panel is drawn from, shared by its source files.

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImVec4 kAccent(0.55f, 0.75f, 1.0f, 1.0f);

// A feature number in words, in that language.
inline std::string LocalFeature(ic::FeatureKind kind, std::size_t index, const ic::PreprocessSpec& spec) {
    return ic::DescribeFeature(kind, index, spec, HelpLanguage());
}

// The indexes of the count largest values by magnitude, largest first.
inline std::vector<std::size_t> Strongest(const std::vector<float>& values, std::size_t count) {
    std::vector<std::size_t> order(values.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    count = std::min(count, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count), order.end(),
                      [&](std::size_t a, std::size_t b) { return std::abs(values[a]) > std::abs(values[b]); });
    order.resize(count);
    return order;
}

// A page title in a larger size.
void Heading(const char* text);

// A paragraph in the help language, wrapped; dim for side notes.
void Lead(const ic::Text& text);
void Note(const ic::Text& text);

// A label and a value on one line, the value emphasised.
void Fact(const char* label, const char* value, const ImVec4& colour = kAccent);

// A formula in a frame, in a larger size.
void Formula(const char* text);

// Text in a larger size, for the one number or verdict a page is about.
void Big(const char* text, const ImVec4& colour);

// The size a picture takes inside a square box, keeping its proportions.
ImVec2 Fit(const Texture& texture, float side);

// Draws an image and, while hovered, says which pixel is under the cursor and its
// value. Returns the rectangle it took on screen as x, y, width, height.
ImVec4 Picture(const char* id, const Texture& texture, const ic::Image& image, float side);

// A picture with a caption under it, as one group.
void Captioned(const char* id, const Texture& texture, const ic::Image& image, float side,
               const char* caption);

// A table of numbers drawn as cells: each cell shaded by its value between low and
// high (grey, or blue-white-red when signed) with the value printed in it.
void NumberGrid(const char* id, const float* values, int columns, int rows, float cell,
                float low, float high, bool signed_colours, const char* format);

// Before every item of a row but the first: stays on the line when an item of the given
// width still fits beside the last one, and wraps otherwise.
void NextInRow(float width);

// --- Page structure ---------------------------------------------------------------------
// Every classifier page is built the same way, so a reader always knows where to look:
// a framed explanation in plain words, then titled sections (what is on this image, the
// formula with every symbol explained, the calculation, the check against the model).

// The plain-words explanation that opens a page, in a framed card.
void Plain(const ic::Text& text);

// While hidden, Plain draws nothing: a detailed page shown under Details of a simple one
// would otherwise repeat the explanation the simple page already gave.
void HidePlain(bool hidden);


// A titled divider between the sections of a page.
void Section(const char* title);

// One row of a formula's legend: the symbol, what it means, and its value here.
struct Symbol {
    std::string symbol;
    std::string meaning;
    std::string value;
};
// The legend under a formula, as a table; the value column is left out when every value
// is empty.
void Symbols(const char* id, const std::vector<Symbol>& rows);

// A line saying whether what was counted here agrees with the model.
void Verdict(bool agrees, const char* text);

// A number for a sum written out: negative ones in brackets, so "+ (-2.180)" reads as
// adding a negative rather than as a typo.
std::string Bracketed(float value, const char* format = "%.3f");

// printf into a std::string, for table cells and symbol values.
std::string Format(const char* format, ...);

// Distinct, readable colours for up to ten classes, then repeating.
ImU32 ClassColour(int label);

// Class shares as one bar split into coloured parts, the larger parts labelled.
void ClassStrip(const char* id, const std::vector<float>& shares, const std::vector<std::string>& names,
                float width, float height = 22.0f);

// A row of class buttons that wraps, the selected one highlighted and the model's answer
// marked with a star; returns true when one is picked.
bool ClassButtons(const char* id, const std::vector<std::string>& names, int* selected, int answer);

// --- The simple layout -------------------------------------------------------------
// A page says one thing: a sentence in large type, big pictures, one number on a scale,
// the formula in coloured words. Symbols, tables and checks wait under Details.

// The page's one sentence, large and wrapped.
void Headline(const char* text);

// A piece of a formula written in words, in its own colour.
struct Chunk {
    std::string text;
    ImVec4 colour;
};
// A formula in words: coloured pieces on a soft card, wrapping between pieces.
void WordFormula(const std::vector<Chunk>& chunks);

// A bar from left_label to right_label with a marker at share (0..1).
void Meter(const char* id, float share, const char* left_label, const char* right_label, const ImVec4& colour,
           float width);

// A big picture with a big caption under it, optionally framed in a colour.
void Card(const char* id, const Texture& texture, const ic::Image& image, float side, const char* caption,
          const ImVec4& caption_colour, const char* note = nullptr, bool framed = false);

// A big arrow between the pictures of a row, centred on pictures of the given height.
void Arrow(float side, float gap = 14.0f);

// A caption under a picture, a little larger than the text.
void Caption(const char* text, const ImVec4& colour);

// The closed "show the formula and exact numbers" section; true while open.
bool Details(const char* id);

// Draws the closed Details section and, while it is open, the detailed page in it.
template <class Draw>
void DetailsBlock(const char* id, Draw draw) {
    if (Details(id)) {
        HidePlain(true);
        draw();
        HidePlain(false);
    }
}

// The text colour, for pieces of a word formula that need no emphasis.
ImVec4 TextColour();

// The best-scoring classes as bars, the true one marked when known.
void ScoreBars(const ic::Prediction& prediction, const std::vector<std::string>& names,
               int true_label, std::size_t shown = 5);

}  // namespace gui::widgets
