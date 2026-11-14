// The first steps of the panel in the simple layout: the picture, its preparation, the
// numbers it becomes, raw pixels as one list, what the classifier receives, and the
// colour histogram. One sentence, big pictures, the detailed page under Details.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/preprocess.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gui {

using namespace widgets;

namespace {

const ImVec4 kYours(0.45f, 0.75f, 1.0f, 1.0f);
const ImVec4 kResult(0.40f, 0.90f, 0.55f, 1.0f);
const ImU32 kMark = IM_COL32(255, 210, 60, 255);
constexpr float kPictureSide = 260.0f;

// The histogram's own arithmetic: 32 shades of 8 brightness values each.
constexpr int kShades = 32;

int ShadeOf(int value) {
    return std::min(value * kShades / 256, kShades - 1);
}

// A list of numbers drawn as what it is: one long strip, one cell per number in list
// order, shaded by value between low and high. Wrapping it into lines would stack rows of
// the picture under each other and draw ghosts of the image (four digits side by side for
// 128 numbers a line), so a long list scrolls sideways instead. Every group numbers (one
// row of the picture for raw pixels) gets a divider and a label; cells first..last are
// outlined. The strip scrolls to focus whenever focus changes, so it opens where there is
// something to see rather than on a blank background. Returns the cell under the mouse, or -1.
int Strip(const char* id, const std::vector<float>& values, float low, float high, std::size_t group, const char* group_label,
          std::size_t first, std::size_t last, std::size_t focus) {
    if (values.empty()) {
        return -1;
    }
    const float room = std::min(ImGui::GetContentRegionAvail().x - 10.0f, 860.0f);
    const float cell = std::max(8.0f, room / static_cast<float>(values.size()));
    const float height = 34.0f;
    const float labels = ImGui::GetTextLineHeightWithSpacing();
    const float content = cell * static_cast<float>(values.size());
    const bool scrolls = content > room;
    int hovered = -1;
    ImGui::PushID(id);
    if (ImGui::BeginChild("strip", ImVec2(room, labels + height + 6.0f + (scrolls ? ImGui::GetStyle().ScrollbarSize : 0.0f)),
                          ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar)) {
        ImGuiStorage* storage = ImGui::GetStateStorage();
        const ImGuiID shown_key = ImGui::GetID("shown_focus");
        if (storage->GetInt(shown_key, -1) != static_cast<int>(focus)) {
            storage->SetInt(shown_key, static_cast<int>(focus));
            ImGui::SetScrollX(std::max(0.0f, cell * static_cast<float>(focus) - room * 0.3f));
        }
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("cells", ImVec2(content, labels + height));
        const bool over = ImGui::IsItemHovered();
        ImDrawList* draw = ImGui::GetWindowDrawList();
        const float span = high > low ? high - low : 1.0f;
        const float scroll = ImGui::GetScrollX();
        const auto from = static_cast<std::size_t>(std::max(0.0f, scroll / cell));
        const auto to = std::min(values.size(), static_cast<std::size_t>((scroll + room) / cell) + 2);
        const float top = origin.y + labels;
        // Group labels start a little before the visible part, so a label whose divider has
        // just scrolled out of view still shows.
        const std::size_t label_from = group > 0 ? from - std::min(from, group) : from;
        for (std::size_t i = label_from; i < to; ++i) {
            const float x = origin.x + static_cast<float>(i) * cell;
            if (i >= from) {
                const float level = std::clamp((values[i] - low) / span, 0.0f, 1.0f);
                const auto grey = static_cast<int>(30.0f + level * 225.0f);
                draw->AddRectFilled(ImVec2(x, top), ImVec2(x + cell, top + height), IM_COL32(grey, grey, grey, 255));
                draw->AddLine(ImVec2(x, top), ImVec2(x, top + height), IM_COL32(15, 16, 22, 255));
            }
            if (group > 0 && i % group == 0) {
                draw->AddLine(ImVec2(x, top - 4.0f), ImVec2(x, top + height + 2.0f), IM_COL32(110, 190, 255, 255), 2.0f);
                char label[64];
                std::snprintf(label, sizeof(label), group_label, static_cast<int>(i / group) + 1, i + 1);
                // A label whose divider has scrolled off the left keeps to the visible edge,
                // until the next group's label would run into it.
                const float next = origin.x + static_cast<float>(i + group) * cell;
                const float left = std::min(std::max(x + 3.0f, origin.x + scroll + 3.0f), next - ImGui::CalcTextSize(label).x - 6.0f);
                draw->AddText(ImVec2(left, origin.y), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
            } else if (group == 0 && i >= from && i % 8 == 0) {
                char label[16];
                std::snprintf(label, sizeof(label), "%zu", i + 1);
                draw->AddText(ImVec2(x + 2.0f, origin.y), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
            }
        }
        if (first <= last && last < values.size()) {
            const float x0 = origin.x + static_cast<float>(first) * cell;
            const float x1 = origin.x + static_cast<float>(last + 1) * cell;
            draw->AddRect(ImVec2(x0 - 1.0f, top - 2.0f), ImVec2(x1 + 1.0f, top + height + 2.0f), kMark, 0.0f, 0, 3.0f);
        }
        if (over) {
            const auto index = static_cast<std::size_t>((ImGui::GetIO().MousePos.x - origin.x) / cell);
            hovered = index < values.size() ? static_cast<int>(index) : -1;
        }
    }
    ImGui::EndChild();
    ImGui::PopID();
    return hovered;
}

// The 32 shades from black to white as a strip, one of them outlined.
void ShadeStrip(const char* id, float width, int marked, int channel, int channels) {
    const float cell = width / static_cast<float>(kShades);
    const float height = 30.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(width, height + ImGui::GetTextLineHeightWithSpacing()));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    for (int s = 0; s < kShades; ++s) {
        const float level = (static_cast<float>(s) + 0.5f) / static_cast<float>(kShades);
        ImVec4 fill(level, level, level, 1.0f);
        if (channels == 3) {
            fill = ImVec4(channel == 0 ? level : 0.08f, channel == 1 ? level : 0.08f, channel == 2 ? level : 0.08f, 1.0f);
        }
        const ImVec2 at(origin.x + static_cast<float>(s) * cell, origin.y);
        draw->AddRectFilled(at, ImVec2(at.x + cell, at.y + height), ImGui::GetColorU32(fill));
    }
    if (marked >= 0) {
        const ImVec2 at(origin.x + static_cast<float>(marked) * cell, origin.y);
        draw->AddRect(ImVec2(at.x - 2.0f, at.y - 2.0f), ImVec2(at.x + cell + 2.0f, at.y + height + 2.0f), kMark, 0.0f, 0, 3.0f);
    }
    draw->AddText(ImVec2(origin.x, origin.y + height + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), L("black", "чорне"));
    const char* white = L("white", "біле");
    draw->AddText(ImVec2(origin.x + width - ImGui::CalcTextSize(white).x, origin.y + height + 2.0f),
                  ImGui::GetColorU32(ImGuiCol_TextDisabled), white);
}

void Wrapped(const char* text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
}

}  // namespace

// --- The picture ---------------------------------------------------------------------------

void ExplainPanel::PageImageSimple() {
    if (source_ == Source::kLoaded) {
        Headline(L("Here is your picture. What is on it the model has to work out by itself; the next steps show how.",
                   "Ось ваша картинка. Що на ній, модель має з'ясувати сама; наступні кроки показують, як саме."));
    } else if (true_label_ < 0) {
        Headline(L("Here is the picture we follow through the model step by step.",
                   "Ось картинка, яку ми крок за кроком проведемо крізь модель."));
    } else {
        Headline(Format(held_out_ ? L("Here is the picture we follow through the model step by step. It shows %s, and the "
                                      "model never saw it while learning.",
                                      "Ось картинка, яку ми крок за кроком проведемо крізь модель. На ній - %s, і модель "
                                      "під час навчання її не бачила.")
                                  : L("Here is the picture we follow through the model step by step. It shows %s; the model "
                                      "may have seen it while learning.",
                                      "Ось картинка, яку ми крок за кроком проведемо крізь модель. На ній - %s; модель могла "
                                      "бачити її під час навчання."),
                        ClassName(true_label_))
                     .c_str());
    }
    Card("intro_image", input_texture_, input_, kPictureSide,
         source_ == Source::kLoaded || true_label_ < 0 ? L("the picture", "картинка") : ClassName(true_label_), kYours);
    DetailsBlock("intro_image", [this] { PageImage(); });
}

// --- Preparation -----------------------------------------------------------------------------

void ExplainPanel::PagePreparationSimple() {
    std::string how = Format(L("%d x %d dots", "%d x %d крапок"), spec_.size, spec_.size);
    if (spec_.grayscale && input_.channels != 1) {
        how += L(", grey", ", сіру");
    }
    if (spec_.equalize) {
        how += L(", with its brightness evened out", ", з вирівняною яскравістю");
    }
    Headline(Format(L("First the picture is brought to the form the model learned on: %s.",
                      "Спершу картинку приводять до того вигляду, на якому вчилась модель: %s."),
                    how.c_str())
                 .c_str());
    constexpr float kSide = 190.0f;
    Card("prepare_before", input_texture_, input_, kSide,
         Format(L("before: %d x %d", "було: %d x %d"), input_.width, input_.height).c_str(), TextColour());
    Arrow(kSide);
    Card("prepare_after", prepared_texture_, prepared_, kSide,
         Format(L("after: %d x %d", "стало: %d x %d"), spec_.size, spec_.size).c_str(), kResult);
    ImGui::Spacing();
    Wrapped(Format(L("Why: the model compares pictures dot by dot, so every picture must have exactly as many dots as the ones "
                     "it learned on: %d.",
                     "Навіщо: модель порівнює картинки крапка за крапкою, тож у кожної має бути рівно стільки крапок, як у тих, "
                     "на яких вона вчилась: %d."),
                   spec_.size * spec_.size)
               .c_str());
    if (spec_.equalize) {
        Wrapped(L("Evening out the brightness makes the darkest dot black and the brightest white, so a pale photo and a dark one "
                  "end up alike.",
                  "Вирівнювання яскравості робить найтемнішу крапку чорною, а найсвітлішу білою, тож бліде й темне фото "
                  "стають схожими."));
    }
    DetailsBlock("intro_prepare", [this] { PagePreparation(); });
}

// --- Raw pixels ------------------------------------------------------------------------------

void ExplainPanel::PageRawSimple() {
    const int side = spec_.size;
    const int channels = spec_.Channels();
    Headline(Format(L("With raw pixels nothing more is computed: the numbers are read row by row, like the lines of a book, and "
                      "written out as one long list of %zu numbers. That list is all the model gets.",
                      "Для сирих пікселів більше нічого не рахують: числа читають рядок за рядком, як рядки в книжці, і "
                      "виписують одним довгим списком із %zu чисел. Цей список - усе, що отримає модель."),
                    features_.size())
                 .c_str());

    // Start on the row whose dots differ most among themselves, where there is something
    // to see: the stroke of a digit, the detail of a photo. Measuring ink against the
    // corner instead picked the bottom edge of photographs.
    const ic::Image grey = ic::ToGrayscale(prepared_);
    if (raw_row_ < 0 || raw_row_ >= grey.height) {
        double best = -1.0;
        raw_row_ = 0;
        for (int y = 0; y < grey.height; ++y) {
            double sum = 0.0;
            double squares = 0.0;
            for (int x = 0; x < grey.width; ++x) {
                const double v = grey.pixels[static_cast<std::size_t>(y) * grey.width + x];
                sum += v;
                squares += v * v;
            }
            const double mean = sum / std::max(1, grey.width);
            const double spread = squares / std::max(1, grey.width) - mean * mean;
            if (spread > best) {
                best = spread;
                raw_row_ = y;
            }
        }
    }

    constexpr float kSide = 190.0f;
    ImGui::BeginGroup();
    const ImVec4 box = Picture("raw_rows", prepared_texture_, prepared_, kSide);
    const float dot = box.w / static_cast<float>(std::max(1, side));
    if (ImGui::IsItemActive() || ImGui::IsItemHovered()) {
        raw_row_ = std::clamp(static_cast<int>((ImGui::GetIO().MousePos.y - box.y) / dot), 0, side - 1);
    }
    ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y + dot * static_cast<float>(raw_row_) - 1.0f),
                                        ImVec2(box.x + box.z + 2.0f, box.y + dot * static_cast<float>(raw_row_ + 1) + 1.0f), kMark, 0.0f, 0,
                                        2.0f);
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 20.0f);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, kSide * 0.35f));
    Caption(Format(L("row %d of %d", "рядок %d із %d"), raw_row_ + 1, side).c_str(), kYours);
    ImGui::TextDisabled("%s", L("Move the mouse over the picture to choose another row.", "Ведіть мишею по картинці, щоб обрати інший рядок."));
    ImGui::EndGroup();

    // The chosen row, dot by dot, as numbers.
    std::vector<float> row(static_cast<std::size_t>(side));
    for (int x = 0; x < side && x < grey.width; ++x) {
        row[static_cast<std::size_t>(x)] = grey.pixels[static_cast<std::size_t>(raw_row_) * grey.width + x] / 255.0f;
    }
    const float cell = std::clamp((std::min(ImGui::GetContentRegionAvail().x, 860.0f) - 10.0f) / static_cast<float>(side), 10.0f, 30.0f);
    NumberGrid("raw_row_numbers", row.data(), side, 1, cell, 0.0f, 1.0f, false, cell >= 22.0f ? "%.1f" : "");
    const std::size_t first = static_cast<std::size_t>(raw_row_) * side * channels;
    const std::size_t last = first + static_cast<std::size_t>(side * channels) - 1;
    Caption(Format(L("its %d dots become numbers %zu to %zu of the list", "його %d крапок стають числами №%zu-%zu у списку"), side,
                   first + 1, last + 1)
                .c_str(),
            kResult);

    ImGui::Spacing();
    Section(Format(L("The whole list: %zu numbers, the chosen row outlined", "Увесь список: %zu чисел, обраний рядок обведено"),
                   features_.size())
                .c_str());
    const int hovered = Strip("raw_strip", features_, 0.0f, 1.0f, static_cast<std::size_t>(side * channels),
                              L("row %d: no. %zu", "рядок %d: №%zu"), first, last, first);
    ImGui::TextDisabled("%s", L("Scroll the strip sideways: the rows of the picture follow one another in a single line.",
                                "Прокрутіть стрічку вбік: рядки картинки йдуть один за одним в одну лінію."));
    if (hovered >= 0) {
        ImGui::SetTooltip(L("number %d: %s, value %.3f", "число №%d: %s, значення %.3f"), hovered + 1,
                          LocalFeature(ic::FeatureKind::kRawPixels, static_cast<std::size_t>(hovered), spec_).c_str(),
                          features_[static_cast<std::size_t>(hovered)]);
    }
    if (channels == 3) {
        Wrapped(L("The model learned on colour pictures, so every dot is three numbers in a row: red, green and blue. The table "
                  "above shows their brightness.",
                  "Модель навчалась на кольорових картинках, тому кожна крапка - це три числа поспіль: червоний, зелений і "
                  "синій. Таблиця вище показує їхню яскравість."));
    }
    DetailsBlock("intro_raw", [this] { PageRaw(); });
}

// --- What the classifier receives --------------------------------------------------------------

void ExplainPanel::PageVectorSimple() {
    Headline(Format(L("Whatever the method, the classifier receives only a list of %zu numbers, one after another in a single "
                      "line. Here it is: every cell is one number, brighter means larger.",
                      "Хоч яким був метод, класифікатор отримує лише список із %zu чисел, одне за одним в одну лінію. Ось він: "
                      "кожна клітинка - одне число, світліша - більше."),
                    features_.size())
                 .c_str());
    if (features_.empty()) {
        return;
    }
    const auto [low, high] = std::minmax_element(features_.begin(), features_.end());
    // Raw pixels: a divider at the start of every row of the picture, as on the raw pixels page.
    const bool raw = kind_.value_or(ic::FeatureKind::kRawPixels) == ic::FeatureKind::kRawPixels;
    // Opens on the first number clearly above the smallest: for a digit, where the ink starts.
    const float threshold = *low + (*high - *low) * 0.3f;
    const auto first_ink = std::find_if(features_.begin(), features_.end(), [&](float v) { return v > threshold; });
    const auto focus = static_cast<std::size_t>(std::distance(features_.begin(), first_ink == features_.end() ? features_.begin() : first_ink));
    const int hovered = Strip("vector_strip", features_, *low, *high, raw ? static_cast<std::size_t>(spec_.size * spec_.Channels()) : 0,
                              L("row %d: no. %zu", "рядок %d: №%zu"), 1, 0, focus);
    if (hovered >= 0) {
        ImGui::SetTooltip(L("number %d: %s, value %.3f", "число №%d: %s, значення %.3f"), hovered + 1,
                          LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), static_cast<std::size_t>(hovered), spec_).c_str(),
                          features_[static_cast<std::size_t>(hovered)]);
    }
    ImGui::TextDisabled("%s", L("Move the mouse over the strip to see what each number measures; a long one scrolls sideways.",
                                "Наведіть мишу на стрічку, щоб побачити, що вимірює кожне число; довгу - прокрутіть убік."));
    ImGui::Spacing();
    Wrapped(L("The picture itself is not passed on: from here on the model works with these numbers only.",
              "Самої картинки далі немає: звідси модель працює лише з цими числами."));
    DetailsBlock("intro_vector", [this] { PageVector(); });
}

// --- Colour histogram --------------------------------------------------------------------------

void ExplainPanel::PageHistogramPixelSimple() {
    Headline(L("The histogram does not care where a dot is, only how bright it is. The scale from black to white is cut into "
               "32 shades, and every dot falls into one of them. Click a dot on the picture.",
               "Гістограмі байдуже, де стоїть крапка, - важливо лише, наскільки вона світла. Шкалу від чорного до білого "
               "ділять на 32 відтінки, і кожна крапка потрапляє в один із них. Клацніть крапку на картинці."));
    if (prepared_.Empty()) {
        return;
    }
    const int channels = std::max(1, prepared_.channels);
    constexpr float kSide = 190.0f;
    ImGui::BeginGroup();
    const ImVec4 box = Picture("hist_simple_pick", prepared_texture_, prepared_, kSide);
    const float dot = box.z / static_cast<float>(std::max(1, prepared_.width));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        hist_pixel_x_ = std::clamp(static_cast<int>((mouse.x - box.x) / dot), 0, prepared_.width - 1);
        hist_pixel_y_ = std::clamp(static_cast<int>((mouse.y - box.y) / dot), 0, prepared_.height - 1);
        hist_channel_ = 0;
        hist_bin_ = ShadeOf(prepared_.pixels[(static_cast<std::size_t>(hist_pixel_y_) * prepared_.width + hist_pixel_x_) * channels]);
    }
    const ImVec2 at(box.x + static_cast<float>(hist_pixel_x_) * dot, box.y + static_cast<float>(hist_pixel_y_) * dot);
    ImGui::GetWindowDrawList()->AddRect(ImVec2(at.x - 2.0f, at.y - 2.0f), ImVec2(at.x + dot + 2.0f, at.y + dot + 2.0f), kMark, 0.0f, 0, 2.5f);
    Caption(L("the chosen dot", "обрана крапка"), kYours);
    ImGui::EndGroup();
    Arrow(kSide);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, 30.0f));
    const float width = std::max(280.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 520.0f));
    const std::size_t place = (static_cast<std::size_t>(hist_pixel_y_) * prepared_.width + hist_pixel_x_) * channels;
    for (int c = 0; c < channels; ++c) {
        const int value = prepared_.pixels[place + static_cast<std::size_t>(c)];
        ImGui::PushID(c);
        ShadeStrip("shades", width, ShadeOf(value), c, channels);
        ImGui::PopID();
        const char* names[3] = {L("red", "червоний"), L("green", "зелений"), L("blue", "синій")};
        Caption(channels == 1 ? Format(L("shade %d of 32", "відтінок %d із 32"), ShadeOf(value) + 1).c_str()
                              : Format(L("%s: shade %d of 32", "%s: відтінок %d із 32"), names[c], ShadeOf(value) + 1).c_str(),
                kResult);
    }
    ImGui::EndGroup();
    if (channels == 3) {
        Wrapped(L("In a colour picture every dot is counted three times: once by its red, once by its green and once by its blue.",
                  "У кольоровій картинці кожну крапку рахують тричі: за червоним, за зеленим і за синім."));
    }
    DetailsBlock("hist_pixel", [this] { PageHistogramPixel(); });
}

void ExplainPanel::PageHistogramCountSimple() {
    Headline(Format(L("Now all %d dots are sorted by shade and counted. Each bar is one shade; its height is how much of the "
                      "picture has that shade. These bars are the numbers the classifier gets.",
                      "Тепер усі %d крапок розкладають за відтінками й рахують. Кожен стовпчик - один відтінок; його висота - "
                      "яка частка картинки має цей відтінок. Ці стовпчики й є числами, які отримає класифікатор."),
                    prepared_.width * prepared_.height)
                 .c_str());
    constexpr float kSide = 190.0f;
    ImGui::BeginGroup();
    Picture("hist_simple_count", prepared_texture_, prepared_, kSide);
    Caption(L("your picture", "ваша картинка"), kYours);
    ImGui::EndGroup();
    Arrow(kSide);
    ImGui::BeginGroup();
    DrawFingerprint("hist_simple_bars", features_, nullptr, std::max(260.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 480.0f)),
                    kResult);
    Caption(L("how many dots of each shade", "скільки крапок кожного відтінку"), kResult);
    ImGui::EndGroup();
    Wrapped(L("On a digit most dots are background, so the bar at one end is far the tallest; the stroke is in the few bars at "
              "the other end.",
              "На цифрі більшість крапок - тло, тож стовпчик з одного краю набагато вищий; сама риска - у кількох стовпчиках з "
              "іншого краю."));
    DetailsBlock("hist_count", [this] { PageHistogramCount(); });
}

void ExplainPanel::PageHistogramLostSimple() {
    Headline(L("The histogram does not remember where the dots were. Shuffle all the dots of the picture, and for the histogram "
               "it is still the same picture.",
               "Де стояли крапки, гістограма не пам'ятає. Перемішайте всі крапки картинки - і для гістограми це та сама картинка."));
    if (prepared_.Empty()) {
        return;
    }
    constexpr float kSide = 170.0f;
    Card("hist_simple_original", prepared_texture_, prepared_, kSide, L("your picture", "ваша картинка"), kYours);
    ImGui::SameLine(0.0f, 24.0f);
    Card("hist_simple_shuffled", hist_shuffled_texture_, hist_shuffled_, kSide, L("the same dots, shuffled", "ті самі крапки, перемішані"),
         kYours);
    std::size_t equal = 0;
    for (std::size_t i = 0; i < features_.size() && i < hist_shuffled_features_.size(); ++i) {
        equal += features_[i] == hist_shuffled_features_[i] ? 1 : 0;
    }
    ImGui::SameLine(0.0f, 28.0f);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, kSide * 0.3f));
    Big(Format(L("histograms: %zu of %zu numbers the same", "гістограми: %zu з %zu чисел однакові"), equal, features_.size()).c_str(),
        equal == features_.size() ? kGood : kWarn);
    ImGui::EndGroup();

    if (hist_rival_ >= 0 && hist_rival_features_.size() == features_.size()) {
        Section(L("A real picture of another class with almost the same histogram", "Справжня картинка іншого класу з майже такою самою гістограмою"));
        const int own = true_label_ >= 0 ? true_label_ : prediction_.label;
        Card("hist_simple_this", prepared_texture_, prepared_, kSide, ClassName(own), kYours);
        ImGui::SameLine(0.0f, 24.0f);
        Card("hist_simple_rival", hist_rival_texture_, hist_rival_image_, kSide, ClassName(hist_rival_label_), kWarn);
        ImGui::SameLine(0.0f, 28.0f);
        ImGui::BeginGroup();
        ImGui::Dummy(ImVec2(0.0f, 10.0f));
        DrawFingerprintDifference("hist_simple_both", features_, hist_rival_features_, 260.0f, kYours, kWarn);
        ImGui::TextDisabled("%s", L("blue: yours, yellow: the other", "синє - ваша, жовте - інша"));
        ImGui::EndGroup();
    }
    Wrapped(L("That is why the histogram does poorly on digits, where the class is in the shape, and better where the class shows "
              "in the colours themselves: sky, grass, snow.",
              "Тому гістограма погано працює на цифрах, де клас - у формі, і краще там, де клас видно за самими кольорами: небо, "
              "трава, сніг."));
    DetailsBlock("hist_lost", [this] { PageHistogramLost(); });
}

}  // namespace gui
