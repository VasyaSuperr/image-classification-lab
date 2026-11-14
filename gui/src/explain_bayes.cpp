// Naive Bayes, step by step on the image being explained: the mean and spread one number
// has in two classes, that number's term of the score worked out, the evidence of every
// number, and the scores of all classes, checked against the ones the model returned.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/dataset.h"
#include "ic/naive_bayes.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <optional>
#include <utility>

namespace gui {

using namespace widgets;

namespace {

constexpr float kLogTwoPi = 1.8378771f;  // the constant the model's own sum uses
constexpr std::size_t kListed = 8;

const ImU32 kWinnerColour = IM_COL32(240, 100, 90, 255);  // red, as on the evidence map
const ImU32 kOtherColour = IM_COL32(90, 150, 250, 255);   // blue
const ImU32 kSelected = IM_COL32(255, 210, 60, 255);

ImVec4 Colour(ImU32 colour) {
    return ImGui::ColorConvertU32ToFloat4(colour);
}

ImU32 Faded(ImU32 colour, unsigned alpha) {
    return (colour & ~IM_COL32_A_MASK) | (alpha << IM_COL32_A_SHIFT);
}

float BellHeight(float x, float mean, float variance) {
    const float diff = x - mean;
    return std::exp(-0.5f * diff * diff / variance) / std::sqrt(6.2831853f * variance);
}

// "numbers argue for", with the Ukrainian form the count asks for.
const char* NumbersArgue(std::size_t count) {
    if (HelpLanguage() == ic::Language::kEnglish) {
        return count == 1 ? "number argues for" : "numbers argue for";
    }
    const std::size_t tens = count % 100;
    const std::size_t ones = count % 10;
    if (ones == 1 && tens != 11) {
        return "число говорить за";
    }
    if (ones >= 2 && ones <= 4 && (tens < 12 || tens > 14)) {
        return "числа говорять за";
    }
    return "чисел говорять за";
}

// One class on the value chart: its training values of the number and the bell curve
// the model keeps for it.
struct Series {
    std::vector<float> values;
    float mean = 0.0f;
    float variance = 1.0f;
    ImU32 colour = 0;
};

// Values along the bottom, curve height up. The training values as a faint histogram on
// the same scale as the curve, the curve over it, and this image's value as a vertical
// line with a dot where it meets each curve. A curve far taller than the other is cut at
// the top and marked, or the lower one would flatten into the axis.
void ValueChart(const char* id, const Series* series, std::size_t count, float x, ImVec2 size) {
    float low = x;
    float high = x;
    for (std::size_t s = 0; s < count; ++s) {
        const float spread = std::sqrt(series[s].variance);
        low = std::min(low, series[s].mean - 3.5f * spread);
        high = std::max(high, series[s].mean + 3.5f * spread);
        for (float value : series[s].values) {
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    if (high - low < 1e-6f) {
        low -= 0.5f;
        high += 0.5f;
    }
    const float pad = (high - low) * 0.04f;
    low -= pad;
    high += pad;

    constexpr int kBins = 30;
    const float bin = (high - low) / static_cast<float>(kBins);
    std::vector<std::vector<float>> bars(count, std::vector<float>(kBins, 0.0f));
    std::vector<float> peaks(count, 0.0f);
    for (std::size_t s = 0; s < count; ++s) {
        for (float value : series[s].values) {
            bars[s][static_cast<std::size_t>(std::clamp(static_cast<int>((value - low) / bin), 0, kBins - 1))] += 1.0f;
        }
        // Scaled like a density, so the bars and the curve share one axis.
        const float scale = series[s].values.empty() ? 0.0f : 1.0f / (static_cast<float>(series[s].values.size()) * bin);
        for (float& bar : bars[s]) {
            bar *= scale;
        }
        peaks[s] = BellHeight(series[s].mean, series[s].mean, series[s].variance);
    }
    // Scaled to the curves, which are what the model keeps. A pixel is mostly 0 in most
    // images, and a bar of all those zeros would otherwise squash the curves flat.
    const float lowest_peak = *std::min_element(peaks.begin(), peaks.end());
    const float top = std::min(*std::max_element(peaks.begin(), peaks.end()), 5.0f * lowest_peak) * 1.1f;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float labels = ImGui::GetTextLineHeightWithSpacing();
    ImGui::InvisibleButton(id, ImVec2(size.x, size.y + labels));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 corner(origin.x + size.x, origin.y + size.y);
    draw->AddRectFilled(origin, corner, ImGui::GetColorU32(ImGuiCol_FrameBg));
    draw->PushClipRect(origin, corner, true);
    const auto to_x = [&](float value) { return origin.x + (value - low) / (high - low) * size.x; };
    const auto to_y = [&](float height) { return origin.y + size.y * (1.0f - std::min(height, top) / top); };

    for (std::size_t s = 0; s < count; ++s) {
        for (int b = 0; b < kBins; ++b) {
            const float height = bars[s][static_cast<std::size_t>(b)];
            if (height > 0.0f) {
                const float left = to_x(low + static_cast<float>(b) * bin) + 0.5f;
                const float right = to_x(low + static_cast<float>(b + 1) * bin) - 0.5f;
                draw->AddRectFilled(ImVec2(left, to_y(height)), ImVec2(right, corner.y), Faded(series[s].colour, 60));
                if (height > top) {
                    // Two slashes across the bar: it goes on above the frame.
                    for (int k = 0; k < 2; ++k) {
                        const float y = origin.y + 8.0f + static_cast<float>(k + 2 * static_cast<int>(s)) * 5.0f;
                        draw->AddLine(ImVec2(left - 1.0f, y + 3.0f), ImVec2(right + 1.0f, y - 3.0f), series[s].colour, 2.0f);
                    }
                }
            }
        }
    }
    for (std::size_t s = 0; s < count; ++s) {
        constexpr int kPoints = 240;
        ImVec2 points[kPoints];
        for (int p = 0; p < kPoints; ++p) {
            const float value = low + (high - low) * static_cast<float>(p) / static_cast<float>(kPoints - 1);
            points[p] = ImVec2(to_x(value), to_y(BellHeight(value, series[s].mean, series[s].variance)));
        }
        draw->AddPolyline(points, kPoints, series[s].colour, ImDrawFlags_None, 2.0f);
        if (BellHeight(series[s].mean, series[s].mean, series[s].variance) > top) {
            const char* cut = L("cut, goes higher", "обрізано, вище");
            draw->AddText(ImVec2(to_x(series[s].mean) + 4.0f, origin.y + 2.0f), series[s].colour, cut);
        }
    }
    const float line = to_x(x);
    draw->AddLine(ImVec2(line, origin.y), ImVec2(line, corner.y), kSelected, 2.0f);
    for (std::size_t s = 0; s < count; ++s) {
        draw->AddCircleFilled(ImVec2(line, to_y(BellHeight(x, series[s].mean, series[s].variance))), 5.0f,
                              series[s].colour);
        draw->AddCircle(ImVec2(line, to_y(BellHeight(x, series[s].mean, series[s].variance))), 5.0f, kSelected);
    }
    draw->PopClipRect();
    draw->AddRect(origin, corner, ImGui::GetColorU32(ImGuiCol_Border));

    char text[64];
    std::snprintf(text, sizeof(text), "x = %.3f", x);
    const float width = ImGui::CalcTextSize(text).x;
    const float x_left = std::clamp(line - width * 0.5f, origin.x, corner.x - width);
    draw->AddText(ImVec2(x_left, corner.y + 2.0f), kSelected, text);
    // The ends of the scale, where the value's own label leaves room for them.
    std::snprintf(text, sizeof(text), "%.2f", low);
    if (origin.x + ImGui::CalcTextSize(text).x + 8.0f < x_left) {
        draw->AddText(ImVec2(origin.x, corner.y + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
    }
    std::snprintf(text, sizeof(text), "%.2f", high);
    const float high_left = corner.x - ImGui::CalcTextSize(text).x;
    if (high_left > x_left + width + 8.0f) {
        draw->AddText(ImVec2(high_left, corner.y + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
    }

    if (ImGui::IsItemHovered()) {
        const float value = low + (ImGui::GetIO().MousePos.x - origin.x) / size.x * (high - low);
        ImGui::BeginTooltip();
        ImGui::Text(L("value %.3f", "значення %.3f"), value);
        for (std::size_t s = 0; s < count; ++s) {
            ImGui::TextColored(Colour(series[s].colour), L("curve height %.4f", "висота кривої %.4f"),
                               BellHeight(value, series[s].mean, series[s].variance));
        }
        ImGui::EndTooltip();
    }
}

const ic::Text kLearnedText = {
    "Naive Bayes learns very little. For every class and every number of the list it keeps two "
    "values, measured on the training images of that class. The mean μ: the usual value of the "
    "number. The spread σ²: how far the values usually stray from it. Pick a number on the image "
    "(click or drag). Below: the training values of that number in the two classes compared, and "
    "the bell curve the model keeps for each.",
    "Наївний Баєс вивчає дуже мало. Для кожного класу й кожного числа списку він зберігає два "
    "значення, виміряні на навчальних зображеннях цього класу. Середнє μ - звичайне значення "
    "числа. Розкид σ² - наскільки значення зазвичай від нього відходять. Оберіть число на "
    "зображенні (клацніть або тягніть). Нижче - навчальні значення цього числа у двох "
    "порівнюваних класах і крива-дзвін, яку модель зберігає для кожного."};
const ic::Text kTermText = {
    "For every number the model asks: how likely is a value like this under the class's bell "
    "curve? The answer is the height of the curve at x (the dots). It takes the logarithm of the "
    "height, because thousands of heights multiplied together would round to zero. The closer x "
    "is to μ, and the narrower the curve, the larger the term.",
    "Для кожного числа модель питає: наскільки ймовірне таке значення під дзвоном цього класу? "
    "Відповідь - висота кривої в точці x (крапки). Береться логарифм висоти, бо тисячі висот, "
    "перемножені, округлились би до нуля. Що ближче x до μ і що вужчий дзвін, то більший доданок."};
const ic::Text kEvidenceText = {
    "The same is done for every number. For each, the difference of its terms in the two classes "
    "is its evidence: plus argues for the answer, minus for the other class. Every number is "
    "judged on its own, as if it had nothing to do with its neighbours: that is the naive part. "
    "Click a place or a row to follow its number on steps 1 and 2.",
    "Те саме робиться для кожного числа. Для кожного різниця його доданків у двох класах - його "
    "доказ: плюс говорить за відповідь, мінус - за інший клас. Кожне число оцінюється окремо, "
    "ніби воно не пов'язане з сусідами: у цьому й «наївність». Клацніть місце або рядок, щоб "
    "простежити його число на кроках 1 і 2."};
const ic::Text kScoresText = {
    "A class's score is the logarithm of its share of the training images plus the terms of all "
    "numbers. The class with the highest score is the answer.",
    "Бал класу - логарифм його частки серед навчальних зображень плюс доданки всіх чисел. "
    "Відповідь - клас із найбільшим балом."};

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildBayes() {
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    const std::size_t columns = features_.size();
    const std::size_t classes = bayes != nullptr ? bayes->LogPriors().size() : 0;
    if (bayes == nullptr || classes < 2 || columns == 0 || bayes->Means().size() != classes * columns ||
        runner_up_ < 0 || !extractor_) {
        return;
    }

    BuildTrainingRows();

    if (kind_ == ic::FeatureKind::kRawPixels) {
        winner_mean_texture_.Upload(ic::RawFeaturesToImage(
            bayes->Means().data() + static_cast<std::size_t>(prediction_.label) * columns, spec_.size, spec_.Channels()));
    }
    SetBayesOther(runner_up_);
    // A new image starts on the number that argued hardest for the answer, the natural
    // first question being why the model said what it said.
    bayes_feature_ = evidence_.empty()
                         ? 0
                         : static_cast<std::size_t>(std::max_element(evidence_.begin(), evidence_.end()) - evidence_.begin());
}

void ExplainPanel::SetBayesOther(int label) {
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || label < 0 || label == prediction_.label) {
        return;
    }
    bayes_other_ = label;
    const std::size_t columns = features_.size();
    const auto winner = static_cast<std::size_t>(prediction_.label);
    const auto other = static_cast<std::size_t>(label);
    evidence_ = ic::NaiveBayesEvidence(*bayes, features_, winner, other);
    strongest_ = Strongest(evidence_, kListed);
    if (kind_ != ic::FeatureKind::kRawPixels || evidence_.empty()) {
        return;
    }
    evidence_texture_.Upload(ic::WeightsToHeatmap(evidence_, spec_.size, spec_.Channels()));
    runner_mean_texture_.Upload(ic::RawFeaturesToImage(bayes->Means().data() + other * columns, spec_.size, spec_.Channels()));
    // The spread as a picture: bright where the class's images differ from each other,
    // dark where they agree. One scale for both classes, so they can be compared.
    const std::vector<float>& variances = bayes->Variances();
    float widest = 1e-6f;
    for (std::size_t f = 0; f < columns; ++f) {
        widest = std::max({widest, std::sqrt(variances[winner * columns + f]), std::sqrt(variances[other * columns + f])});
    }
    std::vector<float> spread(columns);
    for (const auto& [label_index, texture] : {std::pair{winner, &bayes_spread_a_texture_}, std::pair{other, &bayes_spread_b_texture_}}) {
        for (std::size_t f = 0; f < columns; ++f) {
            spread[f] = std::sqrt(variances[label_index * columns + f]) / widest;
        }
        texture->Upload(ic::RawFeaturesToImage(spread.data(), spec_.size, spec_.Channels()));
    }
}

// --- Pieces shared by the pages --------------------------------------------------------

void ExplainPanel::BayesClassPicker() {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(Colour(kWinnerColour), "%s", ClassName(prediction_.label));
    ImGui::SameLine();
    ImGui::TextUnformatted(L("(the answer) compared with", "(відповідь) порівнюємо з"));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(150.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, Colour(kOtherColour));
    const bool open = ImGui::BeginCombo("##bayes_other", ClassName(bayes_other_));
    ImGui::PopStyleColor();
    if (open) {
        for (std::size_t c = 0; c < prediction_.scores.size(); ++c) {
            const int label = static_cast<int>(c);
            if (label != prediction_.label && ImGui::Selectable(ClassName(label), label == bayes_other_)) {
                SetBayesOther(label);
            }
        }
        ImGui::EndCombo();
    }
    if (true_label_ >= 0 && true_label_ != prediction_.label && true_label_ != bayes_other_) {
        ImGui::SameLine();
        char text[1024];
        std::snprintf(text, sizeof(text), L("compare with the right class, %s", "порівняти з правильним класом, %s"),
                      ClassName(true_label_));
        if (ImGui::SmallButton(text)) {
            SetBayesOther(true_label_);
        }
    }
    ImGui::Spacing();
}

void ExplainPanel::BayesFeaturePicker(const char* id, const Texture& texture, const ic::Image& image, float side) {
    FeaturePicker(id, texture, image, side, evidence_, &bayes_feature_);
}

void ExplainPanel::BayesFeatureList(const char* id) {
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || bayes_other_ < 0) {
        return;
    }
    const auto winner = static_cast<std::size_t>(prediction_.label);
    const auto other = static_cast<std::size_t>(bayes_other_);
    if (!ImGui::BeginTable(id, 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    char winner_title[96];
    char other_title[96];
    std::snprintf(winner_title, sizeof(winner_title), "ln p(x | %s)", ClassName(prediction_.label));
    std::snprintf(other_title, sizeof(other_title), "ln p(x | %s)", ClassName(bayes_other_));
    ImGui::TableSetupColumn(L("number", "число"));
    ImGui::TableSetupColumn("x");
    ImGui::TableSetupColumn(winner_title);
    ImGui::TableSetupColumn(other_title);
    ImGui::TableSetupColumn(L("evidence", "доказ"));
    ImGui::TableHeadersRow();
    for (std::size_t f : strongest_) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushID(static_cast<int>(f));
        const std::string name = std::to_string(f + 1) + ". " + LocalFeature(*kind_, f, spec_);
        if (ImGui::Selectable(name.c_str(), f == bayes_feature_, ImGuiSelectableFlags_SpanAllColumns)) {
            bayes_feature_ = f;
        }
        ImGui::PopID();
        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%.3f", features_[f]);
        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(Colour(kWinnerColour), "%.3f", ic::NaiveBayesTerm(*bayes, winner, f, features_[f]));
        ImGui::TableSetColumnIndex(3);
        ImGui::TextColored(Colour(kOtherColour), "%.3f", ic::NaiveBayesTerm(*bayes, other, f, features_[f]));
        ImGui::TableSetColumnIndex(4);
        ImGui::TextColored(Colour(evidence_[f] >= 0.0f ? kWinnerColour : kOtherColour), "%+.3f", evidence_[f]);
    }
    ImGui::EndTable();
}

// --- Bayes 1: the mean and spread of one number ---------------------------------------------

void ExplainPanel::PageBayesLearned() {
    Plain(kLearnedText);
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || evidence_.empty() || bayes_feature_ >= features_.size()) {
        return;
    }
    BayesClassPicker();
    const std::size_t columns = features_.size();
    const std::size_t f = bayes_feature_;
    const int labels[2] = {prediction_.label, bayes_other_};
    const ImU32 colours[2] = {kWinnerColour, kOtherColour};
    const bool placed = ic::FeatureLocation(*kind_, f, spec_).has_value();
    const bool raw = kind_ == ic::FeatureKind::kRawPixels;

    Section(L("Pick a number", "Оберіть число"));
    if (placed) {
        BayesFeaturePicker("bayes_pick1", prepared_texture_, prepared_, 200.0f);
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    char text[1024];
    std::snprintf(text, sizeof(text), L("Number %zu of %zu: %s", "Число %zu з %zu: %s"), f + 1, columns,
                  LocalFeature(*kind_, f, spec_).c_str());
    ImGui::TextUnformatted(text);
    std::snprintf(text, sizeof(text), "x = %.3f", features_[f]);
    Fact(L("In this image:", "У цього зображення:"), text, Colour(kSelected));
    if (raw) {
        // What the model keeps for every pixel at once, as pictures; the frame marks the
        // pixel followed, and a click on any of them picks another.
        ImGui::Spacing();
        const char* ids[4] = {"bayes_mean_a", "bayes_spread_a", "bayes_mean_b", "bayes_spread_b"};
        const Texture* textures[4] = {&winner_mean_texture_, &bayes_spread_a_texture_, &runner_mean_texture_,
                                      &bayes_spread_b_texture_};
        for (int i = 0; i < 4; ++i) {
            if (i > 0) {
                ImGui::SameLine(0.0f, i == 2 ? 20.0f : 8.0f);
            }
            ImGui::BeginGroup();
            BayesFeaturePicker(ids[i], *textures[i], ic::Image{}, 96.0f);
            std::snprintf(text, sizeof(text), i % 2 == 0 ? "μ %s" : "σ %s", ClassName(labels[i / 2]));
            ImGui::TextColored(Colour(colours[i / 2]), "%s", text);
            ImGui::EndGroup();
        }
        Note({"μ: the average image of the class. σ: bright where the class's images differ from each "
              "other, dark where they all agree.",
              "μ - середнє зображення класу. σ - світле там, де зображення класу відрізняються одне від "
              "одного, темне - де всі однакові."});
    }
    ImGui::EndGroup();
    if (!placed) {
        Note({"This kind of number has no place on the image; pick one from the weightiest:",
              "Таке число не має місця на зображенні; оберіть одне з найвагоміших:"});
        BayesFeatureList("bayes_list1");
    }
    ImGui::Spacing();

    Section(L("Its values in the training images", "Його значення в навчальних зображеннях"));
    // The training values of this number in both classes, as the model met them.
    Series series[2];
    for (int s = 0; s < 2; ++s) {
        const auto label = static_cast<std::size_t>(labels[s]);
        series[s].mean = bayes->Means()[label * columns + f];
        series[s].variance = bayes->Variances()[label * columns + f];
        series[s].colour = colours[s];
        for (std::size_t r = 0; r < train_labels_.size(); ++r) {
            if (train_labels_[r] == labels[s]) {
                series[s].values.push_back(train_features_[r * columns + f]);
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (s > 0) {
            ImGui::SameLine(0.0f, 24.0f);
        }
        ImGui::TextColored(Colour(colours[s]), L("%s: %zu training images, μ = %.3f, σ² = %.4f",
                                                 "%s: %zu навчальних зображень, μ = %.3f, σ² = %.4f"),
                           ClassName(labels[s]), series[s].values.size(), series[s].mean, series[s].variance);
    }
    ValueChart("bayes_chart1", series, 2, features_[f],
               ImVec2(std::min(ImGui::GetContentRegionAvail().x, 640.0f), 170.0f));
    Note({"Bars: how often each value occurred in the training images of the class (a bar cut with slashes "
          "goes on higher). Line: the bell curve with the class's μ and σ², all the model keeps of those bars. "
          "Yellow: this image's value. Where the bars do not look like a bell, the model's picture of the class "
          "is rough: it assumes every number is spread like a bell.",
          "Стовпчики - як часто траплялось кожне значення в навчальних зображеннях класу (стовпчик, "
          "перекреслений рисками, іде вище). Лінія - дзвін із μ і σ² класу: усе, що модель зберігає від цих "
          "стовпчиків. Жовте - значення цього зображення. Де стовпчики не схожі на дзвін, уявлення моделі про "
          "клас грубе: вона вважає, що кожне число розкидане дзвоном."});
    ImGui::Spacing();

    const float smoothing = bayes->Params().variance_smoothing;
    Section(L("The formulas, and a check", "Формули й перевірка"));
    Formula("μ = (x1 + x2 + ... + xN) / N");
    std::snprintf(text, sizeof(text), L("σ² = ((x1 − μ)² + ... + (xN − μ)²) / N + %g (smoothing)",
                                         "σ² = ((x1 − μ)² + ... + (xN − μ)²) / N + %g (згладжування)"),
                  smoothing);
    Formula(text);
    Note({"x1 ... xN: this number in each of the N training images of the class. Smoothing (the Variance "
          "smoothing parameter) keeps σ² above zero where all images of a class agree.",
          "x1 ... xN - це число в кожному з N навчальних зображень класу. Згладжування (параметр Variance "
          "smoothing) не дає σ² стати нулем там, де всі зображення класу однакові."});

    bool all_match = true;
    if (ImGui::BeginTable("bayes_check", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        ImGui::TableSetupColumn("N");
        ImGui::TableSetupColumn(L("μ, counted here", "μ, пораховано тут"));
        ImGui::TableSetupColumn(L("μ in the model", "μ у моделі"));
        ImGui::TableSetupColumn(L("σ², counted here", "σ², пораховано тут"));
        ImGui::TableSetupColumn(L("σ² in the model", "σ² у моделі"));
        ImGui::TableHeadersRow();
        for (int s = 0; s < 2; ++s) {
            const std::vector<float>& values = series[s].values;
            double mean = 0.0;
            for (float value : values) {
                mean += value;
            }
            mean /= static_cast<double>(std::max<std::size_t>(1, values.size()));
            double spread = 0.0;
            for (float value : values) {
                spread += (value - mean) * (value - mean);
            }
            spread = spread / static_cast<double>(std::max<std::size_t>(1, values.size())) + smoothing;
            all_match = all_match && !values.empty() && std::abs(mean - series[s].mean) < 1e-3 &&
                        std::abs(spread - series[s].variance) < 1e-3 + 1e-3 * series[s].variance;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(Colour(colours[s]), "%s", ClassName(labels[s]));
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%zu", values.size());
            ImGui::TableSetColumnIndex(2);
            values.empty() ? ImGui::TextUnformatted("-") : ImGui::Text("%.4f", mean);
            ImGui::TableSetColumnIndex(3);
            ImGui::TextColored(kAccent, "%.4f", series[s].mean);
            ImGui::TableSetColumnIndex(4);
            values.empty() ? ImGui::TextUnformatted("-") : ImGui::Text("%.4f", spread);
            ImGui::TableSetColumnIndex(5);
            ImGui::TextColored(kAccent, "%.4f", series[s].variance);
        }
        ImGui::EndTable();
    }
    if (all_match && train_rows_trained_ && !train_rows_sampled_) {
        ImGui::TextColored(kGood, "%s", L("Counted here from the training images, it matches what the model keeps.",
                                          "Пораховане тут з навчальних зображень збігається з тим, що зберігає модель."));
    } else if (!train_rows_trained_) {
        Note({"The model was loaded from disk, so its training images are not known: the values above are "
              "from the images of the loaded dataset and may differ a little from the model's.",
              "Модель завантажено з диска, тож її навчальні зображення невідомі: значення вище взято із "
              "зображень завантаженого набору й можуть трохи відрізнятись від модельних."});
    } else if (train_rows_sampled_) {
        Note({"Only every few training images are kept for this chart, to save memory, so the numbers counted "
              "here are close to the model's but not exact.",
              "Для цього графіка зберігається лише частина навчальних зображень (заради пам'яті), тож пораховане "
              "тут близьке до модельного, але не точне."});
    } else {
        Note({"The model also learned from altered copies of the training images (augmentation), which are not "
              "counted here, so its numbers differ a little.",
              "Модель училась ще й на змінених копіях навчальних зображень (аугментація), які тут не враховано, "
              "тож її числа трохи інші."});
    }
    std::snprintf(text, sizeof(text),
                  L("The whole model: %zu classes x %zu numbers x 2 (μ and σ²) = %zu values, plus the share of each class.",
                    "Уся модель: %zu класів x %zu чисел x 2 (μ і σ²) = %zu значень, плюс частка кожного класу."),
                  bayes->LogPriors().size(), columns, bayes->LogPriors().size() * columns * 2);
    ImGui::TextDisabled("%s", text);
}

// --- Bayes 2: one number's term, worked out -------------------------------------------------

void ExplainPanel::PageBayesTerm() {
    Plain(kTermText);
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || evidence_.empty() || bayes_feature_ >= features_.size()) {
        return;
    }
    BayesClassPicker();
    const std::size_t columns = features_.size();
    const std::size_t f = bayes_feature_;
    const float x = features_[f];
    const int labels[2] = {prediction_.label, bayes_other_};
    const ImU32 colours[2] = {kWinnerColour, kOtherColour};
    const bool placed = ic::FeatureLocation(*kind_, f, spec_).has_value();

    Section(L("The number and the two curves", "Число і два дзвони"));
    if (placed) {
        BayesFeaturePicker("bayes_pick2", prepared_texture_, prepared_, 150.0f);
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    char text[1024];
    std::snprintf(text, sizeof(text), L("Number %zu of %zu: %s", "Число %zu з %zu: %s"), f + 1, columns,
                  LocalFeature(*kind_, f, spec_).c_str());
    ImGui::TextUnformatted(text);
    std::snprintf(text, sizeof(text), "x = %.3f", x);
    Fact(L("In this image:", "У цього зображення:"), text, Colour(kSelected));
    Series series[2];
    for (int s = 0; s < 2; ++s) {
        const auto label = static_cast<std::size_t>(labels[s]);
        series[s].mean = bayes->Means()[label * columns + f];
        series[s].variance = bayes->Variances()[label * columns + f];
        series[s].colour = colours[s];
    }
    ValueChart("bayes_chart2", series, 2, x, ImVec2(std::min(ImGui::GetContentRegionAvail().x, 520.0f), 140.0f));
    ImGui::EndGroup();
    if (!placed) {
        BayesFeatureList("bayes_list2");
    }
    ImGui::Spacing();

    Section(L("The formula", "Формула"));
    Formula(L("ln p(x | class) = −½ · ( ln 2π + ln σ² + (x − μ)² / σ² )",
              "ln p(x | клас) = −½ · ( ln 2π + ln σ² + (x − μ)² / σ² )"));
    Note({"(x − μ)² / σ²: how far x is from the usual value, measured in spreads, squared; the further, the "
          "lower the term. ln σ²: a wide curve is low everywhere, so a class whose images vary a lot gains "
          "less even where it fits. ln 2π = 1.838 is the same for every class.",
          "(x − μ)² / σ² - наскільки x далеко від звичайного значення, у розкидах, у квадраті; що далі, "
          "то менший доданок. ln σ² - широкий дзвін скрізь низький, тож клас, чиї зображення сильно "
          "різняться, отримує менше навіть там, де значення підходить. ln 2π = 1.838 однаковий для всіх класів."});
    ImGui::Spacing();

    Section(L("The calculation", "Розрахунок"));
    float terms[2] = {};
    for (int s = 0; s < 2; ++s) {
        const float mean = series[s].mean;
        const float variance = series[s].variance;
        const float distance = (x - mean) * (x - mean) / variance;
        terms[s] = ic::NaiveBayesTerm(*bayes, static_cast<std::size_t>(labels[s]), f, x);
        std::snprintf(text, sizeof(text), "ln p(%.3f | %s) = −½ · ( %.3f + ln %.4f + (%.3f − %s)² / %.4f )", x,
                      ClassName(labels[s]), kLogTwoPi, variance, x, Bracketed(mean).c_str(), variance);
        ImGui::TextColored(Colour(colours[s]), "%s", text);
        const float indent = ImGui::CalcTextSize("ln p(").x;
        ImGui::Indent(indent);
        std::snprintf(text, sizeof(text), "= −½ · ( %.3f + %s + %.3f ) = %.3f", kLogTwoPi,
                      Bracketed(std::log(variance)).c_str(), distance, terms[s]);
        ImGui::TextColored(Colour(colours[s]), "%s", text);
        ImGui::Unindent(indent);
        ImGui::Spacing();
    }
    ImGui::Spacing();
    const float evidence = terms[0] - terms[1];
    std::snprintf(text, sizeof(text), L("evidence = %.3f − %s = %+.3f: for %s", "доказ = %.3f − %s = %+.3f: за %s"),
                  terms[0], Bracketed(terms[1]).c_str(), evidence, ClassName(evidence >= 0.0f ? labels[0] : labels[1]));
    Big(text, Colour(evidence >= 0.0f ? kWinnerColour : kOtherColour));
    Note({"The height of the curve is not a probability but a density: a narrow curve rises above 1, so a term "
          "can be positive. Only the comparison between classes matters.",
          "Висота кривої - не ймовірність, а щільність: вузький дзвін піднімається вище за 1, тож доданок буває "
          "й додатним. Важить лише порівняння між класами."});

    // A class whose training images all had the same value here keeps only the
    // smoothing as its spread: any other value then costs a great deal.
    const float smoothing = bayes->Params().variance_smoothing;
    for (int s = 0; s < 2; ++s) {
        if (series[s].variance <= smoothing * 1.5f && std::abs(x - series[s].mean) > 3.0f * std::sqrt(series[s].variance)) {
            std::snprintf(text, sizeof(text),
                          L("In the training images of %s this number hardly ever changes: σ² is almost only the "
                            "smoothing, %g. So a value as far off as %.3f is judged nearly impossible for %s, and "
                            "its term is %.1f. This is why the Variance smoothing parameter matters so much for "
                            "naive Bayes.",
                            "У навчальних зображеннях %s це число майже не змінюється: σ² - майже саме лише "
                            "згладжування, %g. Тому таке далеке значення, як %.3f, вважається для %s майже "
                            "неможливим, і доданок дорівнює %.1f. Ось чому параметр Variance smoothing так впливає "
                            "на наївного Баєса."),
                          ClassName(labels[s]), smoothing, x, ClassName(labels[s]), terms[s]);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kWarn, "%s", text);
            ImGui::PopTextWrapPos();
        }
    }
    ImGui::Spacing();

    if (ImGui::CollapsingHeader(L("This number in every class", "Це число в усіх класах"))) {
        std::vector<std::pair<float, int>> order;
        for (std::size_t c = 0; c < bayes->LogPriors().size(); ++c) {
            order.emplace_back(ic::NaiveBayesTerm(*bayes, c, f, x), static_cast<int>(c));
        }
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (ImGui::BeginTable("bayes_all_classes", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn(L("class", "клас"));
            ImGui::TableSetupColumn("μ");
            ImGui::TableSetupColumn("σ²");
            ImGui::TableSetupColumn(L("ln p(x | class)", "ln p(x | клас)"));
            ImGui::TableHeadersRow();
            for (const auto& [term, label] : order) {
                const auto c = static_cast<std::size_t>(label);
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                const ImVec4 colour = label == labels[0]   ? Colour(kWinnerColour)
                                      : label == labels[1] ? Colour(kOtherColour)
                                                           : ImGui::GetStyleColorVec4(ImGuiCol_Text);
                ImGui::TextColored(colour, "%s", ClassName(label));
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%.4f", bayes->Means()[c * columns + f]);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%.4f", bayes->Variances()[c * columns + f]);
                ImGui::TableSetColumnIndex(3);
                ImGui::Text("%.3f", term);
            }
            ImGui::EndTable();
        }
        Note({"One number alone rarely decides: the next step adds them all up.",
              "Одне число рідко вирішує саме: на наступному кроці їх усі додають."});
    }
}

// --- Bayes 3: the evidence of every number --------------------------------------------------

void ExplainPanel::PageBayesEvidence() {
    Plain(kEvidenceText);
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || evidence_.empty()) {
        return;
    }
    BayesClassPicker();
    char text[1024];
    if (kind_ == ic::FeatureKind::kRawPixels) {
        ImGui::BeginGroup();
        BayesFeaturePicker("bayes_pick3", prepared_texture_, prepared_, 180.0f);
        ImGui::TextDisabled("%s", L("image", "зображення"));
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 20.0f);
        ImGui::BeginGroup();
        BayesFeaturePicker("bayes_evidence_map", evidence_texture_, ic::Image{}, 180.0f);
        std::snprintf(text, sizeof(text), L("evidence: red for %s, blue for %s", "докази: червоне за %s, синє за %s"),
                      ClassName(prediction_.label), ClassName(bayes_other_));
        ImGui::TextDisabled("%s", text);
        ImGui::EndGroup();
        ImGui::Spacing();
    } else if (kind_ == ic::FeatureKind::kHog) {
        BayesFeaturePicker("bayes_pick3", prepared_texture_, prepared_, 180.0f);
        ImGui::Spacing();
    }

    Section(L("All the evidence together", "Усі докази разом"));
    // Plus and minus kept apart, so it can be seen that the answer is a tug of war, not
    // a vote everyone agrees with.
    std::size_t for_count = 0;
    std::size_t against_count = 0;
    double for_sum = 0.0;
    double against_sum = 0.0;
    for (float value : evidence_) {
        if (value > 0.0f) {
            ++for_count;
            for_sum += value;
        } else if (value < 0.0f) {
            ++against_count;
            against_sum += value;
        }
    }
    std::snprintf(text, sizeof(text), "%zu %s %s, %s %+.1f", for_count, NumbersArgue(for_count),
                  ClassName(prediction_.label), L("together", "разом"), for_sum);
    ImGui::TextColored(Colour(kWinnerColour), "%s", text);
    std::snprintf(text, sizeof(text), "%zu %s %s, %s %+.1f", against_count, NumbersArgue(against_count),
                  ClassName(bayes_other_), L("together", "разом"), against_sum);
    ImGui::TextColored(Colour(kOtherColour), "%s", text);
    std::snprintf(text, sizeof(text), L("sum of all %zu pieces of evidence = %.1f %s %.1f = %+.1f",
                                        "сума всіх %zu доказів = %.1f %s %.1f = %+.1f"),
                  evidence_.size(), for_sum, against_sum < 0.0 ? "−" : "+", std::abs(against_sum), for_sum + against_sum);
    Big(text, Colour(for_sum + against_sum >= 0.0 ? kWinnerColour : kOtherColour));
    ImGui::Spacing();

    std::snprintf(text, sizeof(text), L("The %zu weightiest numbers:", "%zu найвагоміших чисел:"), strongest_.size());
    ImGui::TextUnformatted(text);
    BayesFeatureList("bayes_list3");
    // The few loudest numbers and the many quiet ones, apart: the answer often comes from
    // the second, even when the first argue the other way.
    double top_sum = 0.0;
    for (std::size_t f : strongest_) {
        top_sum += evidence_[f];
    }
    std::snprintf(text, sizeof(text),
                  L("These %zu together: %+.1f. The other numbers (%zu) together: %+.1f.",
                    "Ці %zu разом: %+.1f. Решта чисел (%zu) разом: %+.1f."),
                  strongest_.size(), top_sum, evidence_.size() - strongest_.size(), for_sum + against_sum - top_sum);
    ImGui::TextUnformatted(text);
    ImGui::Spacing();
    Note({"Neighbouring pixels of one stroke are almost always bright together, but the model adds them up as "
          "if each were a separate, independent piece of evidence: one stroke is counted many times. That is "
          "why the sums are so large and naive Bayes is often far too sure of itself.",
          "Сусідні пікселі однієї риски майже завжди яскраві разом, але модель додає їх як окремі незалежні "
          "докази: одна риска рахується багато разів. Тому суми такі великі, а наївний Баєс часто занадто "
          "впевнений у собі."});
}

// --- Bayes 4: the scores ---------------------------------------------------------------------

void ExplainPanel::PageBayesScores() {
    Plain(kScoresText);
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    const std::size_t classes = bayes != nullptr ? bayes->LogPriors().size() : 0;
    if (classes == 0 || prediction_.scores.size() != classes) {
        return;
    }
    Section(L("The formula", "Формула"));
    Formula(L("score(class) = ln P(class) + Σ ln p(x[i] | class)", "бал(клас) = ln P(клас) + Σ ln p(x[i] | клас)"));
    char text[1024];
    std::snprintf(text, sizeof(text),
                  L("P(class): the share of the class among the training images. Σ adds the terms of step 2 over all "
                    "%zu numbers.",
                    "P(клас) - частка класу серед навчальних зображень. Σ складає доданки з кроку 2 по всіх %zu числах."),
                  features_.size());
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", text);
    ImGui::PopTextWrapPos();
    ImGui::Spacing();

    struct Row {
        int label = 0;
        float prior = 0.0f;
        double sum = 0.0;
        double score = 0.0;
    };
    std::vector<Row> rows(classes);
    bool all_match = true;
    for (std::size_t c = 0; c < classes; ++c) {
        rows[c].label = static_cast<int>(c);
        rows[c].prior = bayes->LogPriors()[c];
        for (std::size_t f = 0; f < features_.size(); ++f) {
            rows[c].sum += ic::NaiveBayesTerm(*bayes, c, f, features_[f]);
        }
        rows[c].score = rows[c].prior + rows[c].sum;
        // Float sums over thousands of terms differ in the last digits from the model's.
        all_match = all_match && std::abs(rows[c].score - prediction_.scores[c]) <= 1e-3 * std::abs(rows[c].score) + 1e-2;
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.score > b.score; });
    Section(L("Every class", "Кожен клас"));

    if (ImGui::BeginTable("bayes_scores", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        ImGui::TableSetupColumn(L("share P", "частка P"));
        ImGui::TableSetupColumn("ln P");
        ImGui::TableSetupColumn(L("+ Σ terms", "+ Σ доданків"));
        ImGui::TableSetupColumn(L("= score", "= бал"));
        ImGui::TableSetupColumn(L("the model returned", "модель повернула"));
        ImGui::TableHeadersRow();
        for (const Row& row : rows) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const ImVec4 colour = row.label == prediction_.label ? Colour(kWinnerColour)
                                  : row.label == bayes_other_    ? Colour(kOtherColour)
                                                                 : ImGui::GetStyleColorVec4(ImGuiCol_Text);
            ImGui::TextColored(colour, "%s%s", ClassName(row.label),
                               row.label == true_label_ ? L("  (right)", "  (правильний)") : "");
            ImGui::TableSetColumnIndex(1);
            const auto c = static_cast<std::size_t>(row.label);
            if (train_rows_trained_ && c < train_class_rows_.size()) {
                ImGui::Text("%.1f%% (%zu)", std::exp(row.prior) * 100.0f, train_class_rows_[c]);
            } else {
                ImGui::Text("%.1f%%", std::exp(row.prior) * 100.0f);
            }
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%.3f", row.prior);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%.1f", row.sum);
            ImGui::TableSetColumnIndex(4);
            ImGui::TextColored(colour, "%.1f", row.score);
            ImGui::TableSetColumnIndex(5);
            ImGui::TextColored(kAccent, "%.1f", prediction_.scores[c]);
        }
        ImGui::EndTable();
    }
    if (all_match) {
        ImGui::TextColored(kGood, "%s", L("Every score counted here matches the one the model returned.",
                                          "Кожен порахований тут бал збігається з тим, що повернула модель."));
    } else {
        ImGui::TextColored(kWarn, "%s", L("The scores counted here differ from the model's.",
                                          "Пораховані тут бали відрізняються від модельних."));
    }
    ImGui::Spacing();

    if (rows.size() >= 2) {
        const double gap = rows[0].score - rows[1].score;
        std::snprintf(text, sizeof(text), L("Answer: %s, its score is %.1f higher than %s's",
                                            "Відповідь: %s, бал на %.1f більший, ніж у %s"),
                      ClassName(rows[0].label), gap, ClassName(rows[1].label));
        Big(text, kGood);
        // A gap in logarithms is a ratio of probabilities: e to the gap.
        std::snprintf(text, sizeof(text),
                      L("A gap of %.1f in logarithms means %s is e^%.1f ≈ 10^%.0f times more likely than %s, as the model "
                        "counts it. Because every number is counted as independent evidence (step 3), such huge ratios "
                        "are usual: naive Bayes is nearly always \"100%% sure\", even when it is wrong.",
                        "Різниця %.1f у логарифмах означає, що %s, за підрахунком моделі, у e^%.1f ≈ 10^%.0f разів "
                        "імовірніший за %s. Оскільки кожне число рахується як незалежний доказ (крок 3), такі величезні "
                        "відношення звичні: наївний Баєс майже завжди «впевнений на 100%%», навіть коли помиляється."),
                      gap, ClassName(rows[0].label), gap, gap / std::log(10.0), ClassName(rows[1].label));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", text);
        ImGui::PopTextWrapPos();
    }
}

}  // namespace gui
