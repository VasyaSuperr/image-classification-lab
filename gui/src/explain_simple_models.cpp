// The classifiers in the simple layout: per step one sentence in large type, big
// pictures, one result, and the detailed calculation of the step under Details. For
// features other than raw pixels the pictures are their fingerprints: what the model
// actually works with.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/cnn.h"
#include "ic/mlp.h"
#include "ic/naive_bayes.h"
#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/tree.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

const ImVec4 kYours(0.45f, 0.75f, 1.0f, 1.0f);
const ImVec4 kTheirs(1.0f, 0.70f, 0.35f, 1.0f);
const ImVec4 kResult(0.40f, 0.90f, 0.55f, 1.0f);
const ImVec4 kMuted(0.65f, 0.65f, 0.72f, 1.0f);
const ImVec4 kRed(0.95f, 0.45f, 0.40f, 1.0f);
const ImVec4 kBlue(0.45f, 0.60f, 1.0f, 1.0f);
// A side note in dim text, wrapped at the panel's edge.
void Hint(const char* text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", text);
    ImGui::PopTextWrapPos();
}

void Legend() {
    ImGui::TextColored(kRed, "%s", L("red: here it should be bright", "червоне - тут має бути світло"));
    ImGui::SameLine(0.0f, 18.0f);
    ImGui::TextColored(kBlue, "%s", L("blue: here it should be dark", "синє - тут має бути темно"));
}

}  // namespace

// --- Shared pieces -----------------------------------------------------------------------------

void ExplainPanel::ValueBars(const char* id, const std::vector<float>& values, bool percent) {
    if (values.empty()) {
        return;
    }
    std::vector<std::size_t> order(values.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] > values[b]; });
    const float top = values[order.front()];
    const float bottom = values[order.back()];
    if (!ImGui::BeginTable(id, 3, ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    ImGui::TableSetupColumn("class", ImGuiTableColumnFlags_WidthFixed, 150.0f);
    ImGui::TableSetupColumn("bar", ImGuiTableColumnFlags_WidthFixed, 260.0f);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 80.0f);
    for (std::size_t c : order) {
        const bool answer = static_cast<int>(c) == prediction_.label;
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.1f);
        ImGui::TextColored(answer ? kResult : TextColour(), "%s%s", ClassName(static_cast<int>(c)),
                           static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
        ImGui::PopFont();
        ImGui::TableSetColumnIndex(1);
        const float share = percent ? values[c] : (top > bottom ? (values[c] - bottom) / (top - bottom) : 1.0f);
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, answer ? kResult : ImVec4(0.45f, 0.50f, 0.65f, 1.0f));
        ImGui::ProgressBar(std::clamp(share, 0.0f, 1.0f), ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.9f), "");
        ImGui::PopStyleColor();
        ImGui::TableSetColumnIndex(2);
        if (percent) {
            if (values[c] * 100.0f < 0.01f) {
                ImGui::TextUnformatted("<0.01%");
            } else {
                ImGui::Text(values[c] < 0.01f ? "%.2f%%" : "%.1f%%", values[c] * 100.0f);
            }
        } else {
            ImGui::Text("%+.2f", values[c]);
        }
    }
    ImGui::EndTable();
}

void ExplainPanel::AnswerLine() {
    ImGui::Spacing();
    Big(Format(L("Answer: %s", "Відповідь: %s"), ClassName(prediction_.label)).c_str(), kResult);
    if (true_label_ >= 0) {
        ImGui::TextColored(true_label_ == prediction_.label ? kGood : kBad, "%s",
                           true_label_ == prediction_.label ? L("That is right.", "Це правильно.")
                                                            : Format(L("Wrong: it is really %s.", "Помилка: насправді це %s."), ClassName(true_label_)).c_str());
    }
}

std::string ExplainPanel::QuestionWords(const ic::TreeStep& step) const {
    const auto feature = static_cast<std::size_t>(step.feature);
    if (kind_ == ic::FeatureKind::kRawPixels && spec_.Channels() == 1) {
        const std::optional<ic::PixelBox> where = ic::FeatureLocation(*kind_, feature, spec_);
        if (where) {
            // A threshold near 0 asks whether the dot is empty, near 1 whether it is fully
            // bright: say so, rather than "darker than 0.00".
            if (step.threshold < 0.05f) {
                return Format(L("is the dot %d, %d empty (no ink)?", "чи крапка %d, %d порожня (без чорнила)?"), where->x, where->y);
            }
            if (step.threshold > 0.95f) {
                return Format(L("is the dot %d, %d less than fully bright?", "чи крапка %d, %d не зовсім яскрава?"), where->x, where->y);
            }
            return Format(L("is the dot %d, %d darker than %.2f?", "чи крапка %d, %d темніша за %.2f?"), where->x, where->y, step.threshold);
        }
    }
    return Format(L("%s: not more than %.2f?", "%s: не більше за %.2f?"),
                  LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), feature, spec_).c_str(), step.threshold);
}

// --- Nearest centroid -----------------------------------------------------------------------------

void ExplainPanel::PageCentroidsSimple() {
    const auto* centroid = dynamic_cast<const ic::NearestCentroidClassifier*>(active_.Model().get());
    if (centroid == nullptr) {
        return;
    }
    const std::size_t columns = features_.size();
    const std::size_t classes = centroid->Centroids().size() / std::max<std::size_t>(1, columns);
    Headline(Format(L("In training the model laid all the pictures of each class on top of one another into one average picture. "
                      "These %zu averages are the whole model.",
                      "Під час навчання модель наклала всі картинки кожного класу одна на одну в одну середню. Ці %zu середніх - "
                      "уся модель."),
                    classes)
                 .c_str());
    constexpr float kSide = 96.0f;
    for (std::size_t c = 0; c < classes; ++c) {
        if (c > 0) {
            NextInRow(kSide + 16.0f);
        }
        ImGui::PushID(static_cast<int>(c));
        ImGui::BeginGroup();
        if (c < centroid_textures_.size() && centroid_textures_[c]->Valid()) {
            Picture("average", *centroid_textures_[c], ic::Image{}, kSide);
        } else {
            const std::vector<float> average(centroid->Centroids().begin() + static_cast<std::ptrdiff_t>(c * columns),
                                             centroid->Centroids().begin() + static_cast<std::ptrdiff_t>((c + 1) * columns));
            DrawFingerprint("average", average, nullptr, kSide, kTheirs);
        }
        Caption(ClassName(static_cast<int>(c)), kTheirs);
        ImGui::EndGroup();
        ImGui::PopID();
    }
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(kind_ == ic::FeatureKind::kRawPixels
                               ? L("They are blurred because hundreds of different handwritings are laid together: what is left is the "
                                   "typical shape of each class.",
                                   "Вони розмиті, бо разом накладено сотні різних почерків: лишається типова форма кожного класу.")
                               : Format(L("Shown as fingerprints, %s: the average is taken of those numbers, not of the pixels.",
                                          "Показано відбитками - %s: усереднюють саме ці числа, а не пікселі."),
                                        FingerprintName())
                                     .c_str());
    ImGui::PopTextWrapPos();
    DetailsBlock("s_centroids", [this] { PageCentroids(); });
}

void ExplainPanel::PageCentroidCompareSimple() {
    const auto* centroid = dynamic_cast<const ic::NearestCentroidClassifier*>(active_.Model().get());
    const std::size_t columns = features_.size();
    const auto label = static_cast<std::size_t>(prediction_.label);
    if (centroid == nullptr || (label + 1) * columns > centroid->Centroids().size()) {
        return;
    }
    Headline(Format(L("Your picture is compared with every average and the difference is measured. The closest is the average %s.",
                      "Вашу картинку порівнюють з кожною середньою і міряють відмінність. Найближча - середня %s."),
                    ClassName(prediction_.label))
                 .c_str());
    constexpr float kSide = 140.0f;
    const std::vector<float> average(centroid->Centroids().begin() + static_cast<std::ptrdiff_t>(label * columns),
                                     centroid->Centroids().begin() + static_cast<std::ptrdiff_t>((label + 1) * columns));
    Card("s_c_yours", prepared_texture_, prepared_, kSide, L("yours", "ваша"), kYours);
    ImGui::SameLine(0.0f, 28.0f);
    if (label < centroid_textures_.size() && centroid_textures_[label]->Valid()) {
        Card("s_c_average", *centroid_textures_[label], ic::Image{}, kSide,
             Format(L("average %s", "середня %s"), ClassName(prediction_.label)).c_str(), kTheirs);
    }
    if (kind_ != ic::FeatureKind::kRawPixels) {
        ImGui::Spacing();
        ImGui::TextUnformatted(L("What is actually compared:", "Що насправді порівнюють:"));
        ImGui::BeginGroup();
        DrawFingerprint("s_c_fp_yours", features_, nullptr, kSide, kYours, &prepared_texture_);
        Caption(L("your fingerprint", "ваш відбиток"), kYours);
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 28.0f);
        ImGui::BeginGroup();
        DrawFingerprint("s_c_fp_average", average, nullptr, kSide, kTheirs);
        Caption(L("the average's fingerprint", "відбиток середньої"), kTheirs);
        ImGui::EndGroup();
    }
    ImGui::Spacing();
    float farthest = 0.0f;
    for (float score : prediction_.scores) {
        farthest = std::max(farthest, -score);
    }
    const float distance = -prediction_.scores[label];
    ImGui::TextUnformatted(L("Difference from it:", "Відмінність від неї:"));
    Big(Format("%.2f", distance).c_str(), kResult);
    const std::string far_label = Format(L("%.1f: the farthest average", "%.1f: найдальша середня"), farthest);
    Meter("s_c_meter", farthest > 0.0f ? distance / farthest : 0.0f, L("0: identical", "0: однакові"), far_label.c_str(), kResult,
          std::min(460.0f, ImGui::GetContentRegionAvail().x));
    switch (centroid->Params().metric) {
        case ic::DistanceMetric::kEuclidean:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {L(" = square root of the sum, over every number, of ", " = корінь із суми по всіх числах: "), TextColour()},
                         {L("(yours", "(ваше"), kYours},
                         {" − ", TextColour()},
                         {L("the average's)²", "середньої)²"), kTheirs}});
            break;
        case ic::DistanceMetric::kManhattan:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {L(" = the sum, over every number, of how far apart ", " = сума по всіх числах того, наскільки різні "), TextColour()},
                         {L("yours", "ваше"), kYours},
                         {L(" and ", " і "), TextColour()},
                         {L("the average's", "середньої"), kTheirs}});
            break;
        case ic::DistanceMetric::kCosine:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {L(" = 1 − how much ", " = 1 − наскільки "), TextColour()},
                         {L("your numbers", "ваші числа"), kYours},
                         {L(" and ", " і "), TextColour()},
                         {L("the average's", "числа середньої"), kTheirs},
                         {L(" point the same way", " «дивляться» в один бік"), TextColour()}});
            break;
    }
    DetailsBlock("s_centroid_worked", [this] { PageCentroidWorked(); });
}

void ExplainPanel::PageCentroidNearestSimple() {
    Headline(L("The differences from all the averages side by side. The smallest difference is the answer.",
               "Відмінності від усіх середніх поруч. Найменша відмінність - відповідь."));
    std::vector<std::size_t> order(prediction_.scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return prediction_.scores[a] > prediction_.scores[b]; });
    float farthest = 1e-6f;
    for (float score : prediction_.scores) {
        farthest = std::max(farthest, -score);
    }
    if (ImGui::BeginTable("s_c_all", 4, ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("picture", ImGuiTableColumnFlags_WidthFixed, 44.0f);
        ImGui::TableSetupColumn("class", ImGuiTableColumnFlags_WidthFixed, 150.0f);
        ImGui::TableSetupColumn("bar", ImGuiTableColumnFlags_WidthFixed, 260.0f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 70.0f);
        for (std::size_t c : order) {
            const bool answer = static_cast<int>(c) == prediction_.label;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (c < centroid_textures_.size() && centroid_textures_[c]->Valid()) {
                ImGui::PushID(static_cast<int>(c));
                Picture("thumb", *centroid_textures_[c], ic::Image{}, 40.0f);
                ImGui::PopID();
            }
            ImGui::TableSetColumnIndex(1);
            ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.1f);
            ImGui::TextColored(answer ? kResult : TextColour(), "%s%s", ClassName(static_cast<int>(c)),
                               answer ? L("  <- closest", "  <- найближча") : "");
            ImGui::PopFont();
            ImGui::TableSetColumnIndex(2);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, answer ? kResult : ImVec4(0.45f, 0.50f, 0.65f, 1.0f));
            ImGui::ProgressBar(-prediction_.scores[c] / farthest, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.9f), "");
            ImGui::PopStyleColor();
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%.2f", -prediction_.scores[c]);
        }
        ImGui::EndTable();
    }
    AnswerLine();
    DetailsBlock("s_centroid_all", [this] { PageCentroidDistances(); });
}

// --- Naive Bayes ---------------------------------------------------------------------------------

void ExplainPanel::PageBayesLearnedSimple() {
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || bayes_other_ < 0) {
        return;
    }
    Headline(L("For every class the model remembered two things about every number of the picture: what it usually is, and how "
               "much it varies from picture to picture.",
               "Для кожного класу модель запам'ятала дві речі про кожне число картинки: яким воно зазвичай буває і наскільки "
               "змінюється від картинки до картинки."));
    BayesClassPicker();
    constexpr float kSide = 120.0f;
    const int labels[2] = {prediction_.label, bayes_other_};
    const ImVec4 colours[2] = {kYours, kTheirs};
    if (kind_ == ic::FeatureKind::kRawPixels) {
        const Texture* means[2] = {&winner_mean_texture_, &runner_mean_texture_};
        const Texture* spreads[2] = {&bayes_spread_a_texture_, &bayes_spread_b_texture_};
        for (int s = 0; s < 2; ++s) {
            if (s > 0) {
                ImGui::SameLine(0.0f, 40.0f);
            }
            ImGui::BeginGroup();
            ImGui::PushID(s);
            Card("mean", *means[s], ic::Image{}, kSide, Format(L("usual %s", "звичайна %s"), ClassName(labels[s])).c_str(), colours[s]);
            ImGui::SameLine(0.0f, 10.0f);
            Card("spread", *spreads[s], ic::Image{}, kSide, L("where it varies", "де буває різною"), colours[s]);
            ImGui::PopID();
            ImGui::EndGroup();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("Left of each pair: the usual brightness of every dot. Right: bright where the class's pictures differ a "
                                 "lot, dark where they are always the same.",
                                 "Ліворуч у кожній парі - звичайна яскравість кожної крапки. Праворуч - світле там, де картинки класу "
                                 "сильно різняться, темне - де вони завжди однакові."));
        ImGui::PopTextWrapPos();
    } else {
        const std::size_t columns = features_.size();
        for (int s = 0; s < 2; ++s) {
            if (s > 0) {
                ImGui::SameLine(0.0f, 40.0f);
            }
            const auto c = static_cast<std::size_t>(labels[s]);
            const std::vector<float> usual(bayes->Means().begin() + static_cast<std::ptrdiff_t>(c * columns),
                                           bayes->Means().begin() + static_cast<std::ptrdiff_t>((c + 1) * columns));
            ImGui::BeginGroup();
            ImGui::PushID(s);
            DrawFingerprint("usual", usual, nullptr, kSide, colours[s]);
            ImGui::PopID();
            Caption(Format(L("usual %s", "звичайний %s"), ClassName(labels[s])).c_str(), colours[s]);
            ImGui::EndGroup();
        }
        ImGui::TextDisabled(L("The usual fingerprint of each class, %s.", "Звичайний відбиток кожного класу - %s."), FingerprintName());
    }
    DetailsBlock("s_bayes_learned", [this] { PageBayesLearned(); });
}

void ExplainPanel::PageBayesTermSimple() {
    const auto* bayes = dynamic_cast<const ic::NaiveBayesClassifier*>(active_.Model().get());
    if (bayes == nullptr || evidence_.empty() || bayes_feature_ >= features_.size()) {
        return;
    }
    Headline(Format(L("Take one number of the picture (the yellow frame; click another). The model asks: is this value more usual for "
                      "%s or for %s?",
                      "Візьмемо одне число картинки (жовта рамка; клацніть інше). Модель питає: таке значення звичайніше для %s "
                      "чи для %s?"),
                    ClassName(prediction_.label), ClassName(bayes_other_))
                 .c_str());
    BayesClassPicker();
    const std::size_t columns = features_.size();
    const std::size_t f = bayes_feature_;
    if (ic::FeatureLocation(*kind_, f, spec_)) {
        BayesFeaturePicker("s_bayes_pick", prepared_texture_, prepared_, 170.0f);
        ImGui::SameLine(0.0f, 30.0f);
    }
    ImGui::BeginGroup();
    Hint(LocalFeature(*kind_, f, spec_).c_str());
    const float a = bayes->Means()[static_cast<std::size_t>(prediction_.label) * columns + f];
    const float b = bayes->Means()[static_cast<std::size_t>(bayes_other_) * columns + f];
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
    ImGui::TextColored(kYours, L("usually in %s:  %.2f", "зазвичай у %s:  %.2f"), ClassName(prediction_.label), a);
    ImGui::TextColored(kTheirs, L("usually in %s:  %.2f", "зазвичай у %s:  %.2f"), ClassName(bayes_other_), b);
    ImGui::TextColored(kResult, L("in your picture:  %.2f", "у вашій картинці:  %.2f"), features_[f]);
    ImGui::PopFont();
    ImGui::Spacing();
    const float vote = evidence_[f];
    if (std::abs(vote) < 0.05f) {
        Big(L("About equally usual for both: this number decides nothing.", "Приблизно однаково звичайне для обох: це число нічого не вирішує."),
            kMuted);
    } else {
        Big(Format(L("More usual for %s: a vote for %s", "Звичайніше для %s: голос за %s"), ClassName(vote > 0.0f ? prediction_.label : bayes_other_),
                   ClassName(vote > 0.0f ? prediction_.label : bayes_other_))
                .c_str(),
            vote > 0.0f ? kYours : kTheirs);
    }
    ImGui::EndGroup();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("\"Usual\" counts how far the value is from the class's usual value and how much the class varies there: a "
                             "number that hardly ever changes in a class punishes any difference hard.",
                             "«Звичайність» враховує, наскільки значення далеке від звичайного для класу і наскільки клас тут "
                             "змінюється: число, яке в класі майже не змінюється, сильно карає за будь-яку відмінність."));
    ImGui::PopTextWrapPos();
    DetailsBlock("s_bayes_term", [this] { PageBayesTerm(); });
}

void ExplainPanel::PageBayesEvidenceSimple() {
    if (evidence_.empty()) {
        return;
    }
    Headline(L("The same is done for every number on its own, and each gives a small vote. The votes are added up.",
               "Те саме роблять для кожного числа окремо, і кожне дає маленький голос. Голоси складають."));
    BayesClassPicker();
    constexpr float kSide = 170.0f;
    if (kind_ == ic::FeatureKind::kRawPixels) {
        Card("s_bayes_image", prepared_texture_, prepared_, kSide, L("your picture", "ваша картинка"), kYours);
        ImGui::SameLine(0.0f, 30.0f);
        Card("s_bayes_map", evidence_texture_, ic::Image{}, kSide, L("the votes of every dot", "голоси кожної крапки"), kResult);
        ImGui::TextColored(kRed, L("red: a vote for %s", "червоне - голос за %s"), ClassName(prediction_.label));
        ImGui::SameLine(0.0f, 18.0f);
        ImGui::TextColored(kBlue, L("blue: a vote for %s", "синє - голос за %s"), ClassName(bayes_other_));
    }
    double for_sum = 0.0;
    double against_sum = 0.0;
    std::size_t for_count = 0;
    std::size_t against_count = 0;
    for (float value : evidence_) {
        if (value > 0.0f) {
            for_sum += value;
            ++for_count;
        } else if (value < 0.0f) {
            against_sum -= value;
            ++against_count;
        }
    }
    ImGui::Spacing();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
    ImGui::TextColored(kYours, L("for %s: %zu numbers, together %.0f", "за %s: %zu чисел, разом %.0f"), ClassName(prediction_.label), for_count, for_sum);
    ImGui::TextColored(kTheirs, L("for %s: %zu numbers, together %.0f", "за %s: %zu чисел, разом %.0f"), ClassName(bayes_other_), against_count,
                       against_sum);
    ImGui::PopFont();
    Big(Format(L("%s wins this pair by %.0f", "%s перемагає в цій парі на %.0f"), ClassName(for_sum >= against_sum ? prediction_.label : bayes_other_),
               std::abs(for_sum - against_sum))
            .c_str(),
        kResult);
    Hint(L("\"Naive\": every number is judged as if it had nothing to do with its neighbours, although in a picture "
                                "neighbouring dots almost always go together.",
                                "«Наївність»: кожне число оцінюють так, ніби воно не пов'язане з сусідами, хоча на картинці сусідні "
                                "крапки майже завжди йдуть разом."));
    DetailsBlock("s_bayes_evidence", [this] { PageBayesEvidence(); });
}

void ExplainPanel::PageBayesScoresSimple() {
    Headline(L("The votes of all the numbers make up a total for every class. The largest total is the answer.",
               "Голоси всіх чисел складаються в підсумок для кожного класу. Найбільший підсумок - відповідь."));
    ValueBars("s_bayes_scores", prediction_.scores, false);
    Hint(L("The totals are logarithms, so their size means nothing by itself; only which one is the largest matters.",
                                "Підсумки - це логарифми, тож їхня величина сама по собі нічого не означає; важить лише, який найбільший."));
    AnswerLine();
    DetailsBlock("s_bayes_scores_detail", [this] { PageBayesScores(); });
}

// --- Softmax and the linear SVM ------------------------------------------------------------------

void ExplainPanel::PageLinearWeightsSimple() {
    if (kind_ == ic::FeatureKind::kRawPixels) {
        Headline(L("In training the model made a \"stencil\" for every class: one weight for every number of the picture. A plus says "
                   "\"for this class this should be bright\", a minus \"this should be dark\".",
                   "Під час навчання модель зробила для кожного класу «трафарет»: по вазі на кожне число картинки. Плюс каже «у цього "
                   "класу тут має бути світло», мінус - «тут має бути темно»."));
    } else {
        Headline(Format(L("In training the model made a \"stencil\" for every class: one weight for every number of the fingerprint, %s. "
                          "A plus says \"for this class this number should be large\", a minus \"it should be small\".",
                          "Під час навчання модель зробила для кожного класу «трафарет»: по вазі на кожне число відбитка - %s. Плюс "
                          "каже «у цього класу це число має бути великим», мінус - «малим»."),
                        FingerprintName())
                     .c_str());
    }
    constexpr float kSide = 92.0f;
    if (!linear_class_textures_.empty()) {
        for (std::size_t c = 0; c < linear_class_textures_.size(); ++c) {
            if (c > 0) {
                NextInRow(kSide + 16.0f);
            }
            ImGui::PushID(static_cast<int>(c));
            ImGui::BeginGroup();
            const ImVec4 box = Picture("stencil", *linear_class_textures_[c], ic::Image{}, kSide);
            if (static_cast<int>(c) == prediction_.label) {
                ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 3.0f, box.y - 3.0f), ImVec2(box.x + box.z + 3.0f, box.y + box.w + 3.0f),
                                                    ImGui::GetColorU32(kResult), 3.0f, 0, 2.5f);
            }
            Caption(ClassName(static_cast<int>(c)), static_cast<int>(c) == prediction_.label ? kResult : TextColour());
            ImGui::EndGroup();
            ImGui::PopID();
        }
        Legend();
        Hint(L("The redder a place, the more points light there gives the class; the bluer, the more it takes away.",
                                    "Що червоніше місце, то більше балів класу дає світло там; що синіше - то більше забирає."));
    } else {
        LinearClassPicker();
        std::vector<float> weights = ic::ClassWeights(*active_.Model(), static_cast<std::size_t>(linear_class_));
        if (kind_ == ic::FeatureKind::kHog) {
            for (float& w : weights) {
                w = std::max(0.0f, w);
            }
        }
        DrawFingerprint("s_lin_fp", weights, nullptr, 180.0f, kResult);
        Caption(Format(L("the stencil of %s", "трафарет %s"), ClassName(linear_class_)).c_str(), kResult);
        ImGui::TextDisabled(kind_ == ic::FeatureKind::kHog ? L("The edges whose presence adds points to this class.", "Краї, наявність яких додає цьому класу балів.")
                                                           : L("Up: a plus weight, down: a minus weight.", "Вгору - вага плюс, вниз - вага мінус."));
    }
    DetailsBlock("s_linear_weights", [this] { PageLinearWeights(); });
}

void ExplainPanel::PageLinearProductsSimple() {
    if (contributions_.empty()) {
        return;
    }
    if (kind_ == ic::FeatureKind::kRawPixels) {
        Headline(L("The stencil is laid over your picture: a bright dot on a plus adds points, on a minus takes them away. Dark dots give "
                   "nothing.",
                   "Трафарет кладуть на вашу картинку: світла крапка на плюсі додає бали, на мінусі - забирає. Темні крапки нічого не дають."));
    } else {
        Headline(Format(L("The stencil is laid over your picture's fingerprint, %s: every number of it is multiplied by its weight. A "
                          "large number on a plus adds points, on a minus takes them away.",
                          "Трафарет кладуть на відбиток вашої картинки - %s: кожне його число множать на його вагу. Велике число на "
                          "плюсі додає бали, на мінусі - забирає."),
                        FingerprintName())
                     .c_str());
    }
    LinearClassPicker();
    constexpr float kSide = 140.0f;
    if (kind_ == ic::FeatureKind::kRawPixels) {
        Card("s_lin_w", weights_texture_, ic::Image{}, kSide, Format(L("stencil %s", "трафарет %s"), ClassName(linear_class_)).c_str(), kTheirs);
        Arrow(kSide);
        Card("s_lin_x", prepared_texture_, prepared_, kSide, L("your picture", "ваша картинка"), kYours);
        Arrow(kSide);
        Card("s_lin_c", evidence_texture_, ic::Image{}, kSide, L("points of every dot", "бали кожної крапки"), kResult);
        ImGui::TextColored(kRed, "%s", L("red: adds points", "червоне - додає бали"));
        ImGui::SameLine(0.0f, 18.0f);
        ImGui::TextColored(kBlue, "%s", L("blue: takes them away", "синє - забирає"));
    } else {
        // The same picture equation on the fingerprints. HOG strokes cannot be negative, so
        // its stencil and points show only the parts that add.
        std::vector<float> weights = ic::ClassWeights(*active_.Model(), static_cast<std::size_t>(linear_class_));
        std::vector<float> points = contributions_;
        if (kind_ == ic::FeatureKind::kHog) {
            for (float& w : weights) {
                w = std::max(0.0f, w);
            }
            for (float& c : points) {
                c = std::max(0.0f, c);
            }
        }
        ImGui::BeginGroup();
        DrawFingerprint("s_lin_fw", weights, nullptr, kSide, kTheirs);
        Caption(Format(L("stencil %s", "трафарет %s"), ClassName(linear_class_)).c_str(), kTheirs);
        ImGui::EndGroup();
        Arrow(kSide);
        ImGui::BeginGroup();
        DrawFingerprint("s_lin_fx", features_, nullptr, kSide, kYours, &prepared_texture_);
        Caption(L("your fingerprint", "ваш відбиток"), kYours);
        ImGui::EndGroup();
        Arrow(kSide);
        ImGui::BeginGroup();
        DrawFingerprint("s_lin_fc", points, nullptr, kSide, kResult);
        Caption(L("points of every number", "бали кожного числа"), kResult);
        ImGui::EndGroup();
        Hint(kind_ == ic::FeatureKind::kHog ? L("Shown: only the edges that add points.", "Показано лише краї, що додають бали.")
                                            : L("Up: adds points, down: takes them away.", "Вгору - додає бали, вниз - забирає."));
    }
    double plus = 0.0;
    double minus = 0.0;
    for (float value : contributions_) {
        (value >= 0.0f ? plus : minus) += value;
    }
    ImGui::Spacing();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
    ImGui::TextColored(kRed, L("added: %+.1f", "додано: %+.1f"), plus);
    ImGui::SameLine(0.0f, 30.0f);
    ImGui::TextColored(kBlue, L("taken away: %+.1f", "забрано: %+.1f"), minus);
    ImGui::PopFont();
    Big(Format(kind_ == ic::FeatureKind::kRawPixels ? L("Points of the dots for %s: %+.1f", "Бали крапок для %s: %+.1f")
                                                    : L("Points of the numbers for %s: %+.1f", "Бали чисел для %s: %+.1f"),
               ClassName(linear_class_), plus + minus)
            .c_str(),
        kResult);
    Hint(L("On the next step the class's fixed number (the bias) is added to these.", "На наступному кроці до них додається ще стале число класу (зсув)."));
    DetailsBlock("s_linear_products", [this] { PageLinearProducts(); });
}

void ExplainPanel::PageLinearScoresSimple() {
    Headline(L("This is done for every class, each with its own stencil, plus a fixed number for each class (the bias). The class with "
               "the most points wins.",
               "Так роблять для кожного класу, кожен зі своїм трафаретом, плюс стале число для кожного класу (зсув). Перемагає клас "
               "із найбільшими балами."));
    ValueBars("s_linear_scores", linear_scores_, false);
    AnswerLine();
    DetailsBlock("s_linear_scores_detail", [this] { PageLinearScores(); });
}

void ExplainPanel::PageLinearAnswerSimple() {
    const bool softmax = dynamic_cast<const ic::SoftmaxClassifier*>(active_.Model().get()) != nullptr;
    if (softmax) {
        Headline(L("The points are turned into percentages: the more points, the larger the share. Together they make 100%.",
                   "Бали перетворюють на відсотки: що більше балів, то більша частка. Разом - 100%."));
        ValueBars("s_linear_probabilities", prediction_.scores, true);
    } else {
        Headline(L("An SVM simply takes the class with the most points. How far it is ahead of the second is the margin: the larger, the "
                   "surer the answer.",
                   "SVM просто бере клас із найбільшими балами. Наскільки він попереду другого - це запас: що більший, то впевненіша "
                   "відповідь."));
        ValueBars("s_linear_margin", linear_scores_, false);
        if (linear_scores_.size() >= 2) {
            std::vector<float> sorted = linear_scores_;
            std::sort(sorted.begin(), sorted.end(), std::greater<>());
            const float margin = sorted[0] - sorted[1];
            ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
            ImGui::TextColored(kResult, L("margin: %.2f - %.2f = %.2f", "запас: %.2f - %.2f = %.2f"), sorted[0], sorted[1], margin);
            ImGui::PopFont();
            Hint(margin < 1.0f ? L("Less than 1: in training the SVM wanted at least 1, so it is unsure about this picture.",
                                   "Менше за 1: під час навчання SVM хотів щонайменше 1, тож щодо цієї картинки він не впевнений.")
                               : L("At least 1, as the SVM tried to make it for the training pictures: a confident answer.",
                                   "Щонайменше 1, як SVM намагався зробити для навчальних картинок: впевнена відповідь."));
        }
    }
    AnswerLine();
    DetailsBlock("s_linear_answer", [this] { PageLinearAnswer(); });
}

// --- Decision tree and random forest -----------------------------------------------------------

void ExplainPanel::PageTreePathSimple(const ic::DecisionTreeClassifier& tree) {
    if (path_.empty()) {
        return;
    }
    Headline(Format(L("A tree asks questions one by one, each about one number of the picture. Your picture answered %zu questions "
                      "and reached the answer %s.",
                      "Дерево ставить запитання по одному, кожне - про одне число картинки. Ваша картинка відповіла на %zu "
                      "запитань і дійшла до відповіді %s."),
                    path_.size() - 1, ClassName(prediction_.label))
                 .c_str());
    std::vector<std::size_t> asked;
    for (const ic::TreeStep& step : path_) {
        if (step.feature >= 0) {
            asked.push_back(static_cast<std::size_t>(step.feature));
        }
    }
    if (kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog) {
        ImGui::BeginGroup();
        DrawFeatureMap("s_tree_map", asked, 200.0f, -1);
        Hint(L("numbers: where each question looks", "числа - куди дивиться кожне запитання"));
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    for (std::size_t i = 0; i + 1 < path_.size(); ++i) {
        const ic::TreeStep& step = path_[i];
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(Format("%zu. %s", i + 1, QuestionWords(step).c_str()).c_str(), false, 0,
                              ImVec2(ImGui::CalcTextSize(QuestionWords(step).c_str()).x + 40.0f, 0.0f))) {
            page_ = tree_first_page_ + static_cast<int>(i);
        }
        ImGui::PopID();
        ImGui::SameLine();
        ImGui::TextColored(step.went_left ? kGood : kWarn, "%s", step.went_left ? L("yes", "так") : L("no", "ні"));
    }
    ImGui::TextColored(kResult, L("-> leaf: %s", "-> листок: %s"), ClassName(prediction_.label));
    ImGui::EndGroup();
    Hint(L("Click a question to look at it closely.", "Клацніть запитання, щоб розглянути його ближче."));
    DetailsBlock("s_tree_path", [this, &tree] { PageTreePath(tree); });
}

void ExplainPanel::PageTreeQuestionSimple(std::size_t step, const ic::DecisionTreeClassifier& tree) {
    if (step >= path_.size() || path_[step].feature < 0) {
        return;
    }
    const ic::TreeStep& question = path_[step];
    Headline(Format(L("Question %zu: %s", "Запитання %zu: %s"), step + 1, QuestionWords(question).c_str()).c_str());
    std::vector<std::size_t> asked;
    for (std::size_t i = 0; i <= step; ++i) {
        asked.push_back(static_cast<std::size_t>(path_[i].feature));
    }
    if (kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog) {
        DrawFeatureMap("s_tree_question_map", asked, 190.0f, static_cast<int>(step));
        ImGui::SameLine(0.0f, 30.0f);
    }
    ImGui::BeginGroup();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
    ImGui::TextColored(kYours, L("in your picture: %.2f", "у вашій картинці: %.2f"), question.value);
    ImGui::TextColored(kMuted, question.threshold < 0.05f ? L("threshold: %.3f", "поріг: %.3f") : L("threshold: %.2f", "поріг: %.2f"),
                       question.threshold);
    ImGui::PopFont();
    ImGui::Spacing();
    Big(question.went_left ? L("Yes: go left", "Так: ідемо ліворуч") : L("No: go right", "Ні: ідемо праворуч"), question.went_left ? kGood : kWarn);
    Hint(L("blue frame: this question; yellow: the earlier ones", "синя рамка - це запитання; жовті - попередні"));
    ImGui::EndGroup();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("The tree chose this question in training because it splits the training pictures into the two least mixed "
                             "groups; the details show how.",
                             "Дерево обрало це запитання під час навчання, бо воно ділить навчальні картинки на дві найменш "
                             "перемішані групи; як саме - у деталях."));
    ImGui::PopTextWrapPos();
    DetailsBlock("s_tree_question", [this, step, &tree] { PageTreeQuestion(step, tree); });
}

void ExplainPanel::PageTreeLeafSimple(const ic::DecisionTreeClassifier& tree) {
    if (path_.empty()) {
        return;
    }
    Headline(L("The questions led to a leaf. In training, these pictures ended up in the same leaf; the class most of them have is the "
               "answer.",
               "Запитання привели до листка. Під час навчання в той самий листок потрапили ось такі картинки; клас, якого серед "
               "них найбільше, - відповідь."));
    const auto& leaf = tree.Nodes()[static_cast<std::size_t>(path_.back().node)];
    ClassStrip("s_leaf_strip", leaf.distribution, active_.ClassNames(), std::min(520.0f, ImGui::GetContentRegionAvail().x - 8.0f), 30.0f);
    ImGui::Spacing();
    ValueBars("s_leaf_shares", leaf.distribution, true);
    AnswerLine();
    DetailsBlock("s_tree_leaf", [this, &tree] { PageTreeLeaf(tree); });
}

void ExplainPanel::PageForestVotesSimple() {
    Headline(Format(L("A forest is %zu different trees. Each one answers your picture on its own: one square per tree, coloured by its "
                      "answer. Click a square to follow that tree.",
                      "Ліс - це %zu різних дерев. Кожне відповідає на вашу картинку саме: по квадрату на дерево, колір - його "
                      "відповідь. Клацніть квадрат, щоб пройти це дерево."),
                    votes_.size())
                 .c_str());
    HidePlain(true);
    PageForestVotes();
    HidePlain(false);
}

void ExplainPanel::PageForestTreeSimple() {
    const auto* forest = dynamic_cast<const ic::RandomForestClassifier*>(active_.Model().get());
    if (forest == nullptr || votes_.empty() || forest->Trees().empty()) {
        return;
    }
    Headline(L("Any tree of the forest can be followed, like a single decision tree: its questions to your picture and the leaf it "
               "reached.",
               "Будь-яке дерево лісу можна пройти, як окреме дерево рішень: його запитання до вашої картинки і листок, до якого "
               "воно дійшло."));
    int tree_number = forest_tree_ + 1;
    ImGui::SetNextItemWidth(260.0f);
    if (ImGui::SliderInt(L("Tree", "Дерево"), &tree_number, 1, static_cast<int>(votes_.size()))) {
        forest_tree_ = tree_number - 1;
        forest_path_ = ic::TreePath(forest->Trees()[static_cast<std::size_t>(forest_tree_)], features_);
        tree_question_ = 0;
    }
    const ic::DecisionTreeClassifier& tree = forest->Trees()[static_cast<std::size_t>(forest_tree_)];
    std::vector<std::size_t> asked;
    for (const ic::TreeStep& step : forest_path_) {
        if (step.feature >= 0) {
            asked.push_back(static_cast<std::size_t>(step.feature));
        }
    }
    if (kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog) {
        DrawFeatureMap("s_forest_map", asked, 180.0f, -1);
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    for (std::size_t i = 0; i + 1 < forest_path_.size(); ++i) {
        const ic::TreeStep& step = forest_path_[i];
        ImGui::TextUnformatted(Format("%zu. %s", i + 1, QuestionWords(step).c_str()).c_str());
        ImGui::SameLine();
        ImGui::TextColored(step.went_left ? kGood : kWarn, "%s", step.went_left ? L("yes", "так") : L("no", "ні"));
    }
    const int answer = votes_[static_cast<std::size_t>(forest_tree_)];
    ImGui::TextColored(kResult, L("-> leaf: %s", "-> листок: %s"), ClassName(answer));
    ImGui::EndGroup();
    if (!forest_path_.empty()) {
        ImGui::Spacing();
        ImGui::TextUnformatted(L("The pictures of this tree's training selection that ended up in the same leaf:",
                                 "Картинки з навчальної вибірки цього дерева, що потрапили в той самий листок:"));
        const auto& leaf = tree.Nodes()[static_cast<std::size_t>(forest_path_.back().node)];
        ClassStrip("s_forest_leaf", leaf.distribution, active_.ClassNames(), std::min(520.0f, ImGui::GetContentRegionAvail().x - 8.0f), 26.0f);
    }
    Big(Format(L("This tree says: %s", "Це дерево каже: %s"), ClassName(answer)).c_str(), kResult);
    DetailsBlock("s_forest_tree", [this] { PageForestTree(); });
}

void ExplainPanel::PageForestAverageSimple() {
    Headline(L("Every tree gives the class shares of its leaf; the forest averages them. The largest average is the answer.",
               "Кожне дерево дає частки класів у своєму листку; ліс їх усереднює. Найбільше середнє - відповідь."));
    ValueBars("s_forest_average", prediction_.scores, true);
    AnswerLine();
    DetailsBlock("s_forest_average_detail", [this] { PageForestAverage(); });
}

// --- MLP ------------------------------------------------------------------------------------------------

void ExplainPanel::PageMlpShapeSimple() {
    Headline(L("The picture passes through layers of \"neurons\". Each neuron looks for its own pattern; bright circles are the neurons "
               "that fired on your picture. On the right, one neuron per class.",
               "Картинка проходить крізь шари «нейронів». Кожен нейрон шукає свій візерунок; яскраві кружечки - нейрони, що "
               "спрацювали на вашій картинці. Праворуч - по нейрону на клас."));
    DrawMlpDiagram();
    DetailsBlock("s_mlp_shape", [this] { DrawMlpTable(); });
}

void ExplainPanel::PageMlpNeuronSimple() {
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(active_.Model().get());
    if (mlp == nullptr || mlp_top_neurons_.empty() || mlp_trace_.size() < 3) {
        return;
    }
    if (kind_ == ic::FeatureKind::kRawPixels) {
        Headline(L("Every neuron of the first layer has its own pattern (red: here it wants light). The more your picture matches the "
                   "pattern, the stronger the neuron fires. These 8 fired the most:",
                   "Кожен нейрон першого шару має свій візерунок (червоне - тут він хоче світла). Що більше ваша картинка збігається з "
                   "візерунком, то сильніше нейрон спрацьовує. Ці 8 спрацювали найсильніше:"));
    } else {
        Headline(Format(L("Every neuron of the first layer looks for its own pattern in the fingerprint, %s. The more your picture's "
                          "fingerprint matches it, the stronger the neuron fires. These 8 fired the most:",
                          "Кожен нейрон першого шару шукає свій візерунок у відбитку - %s. Що більше відбиток вашої картинки з ним "
                          "збігається, то сильніше нейрон спрацьовує. Ці 8 спрацювали найсильніше:"),
                        FingerprintName())
                     .c_str());
    }
    const std::vector<float>& fired = mlp_trace_[1];
    float strongest = 1e-6f;
    for (std::size_t n : mlp_top_neurons_) {
        strongest = std::max(strongest, fired[n]);
    }
    constexpr float kSide = 84.0f;
    for (std::size_t i = 0; i < mlp_top_neurons_.size(); ++i) {
        const std::size_t n = mlp_top_neurons_[i];
        if (i > 0) {
            NextInRow(kSide + 16.0f);
        }
        ImGui::PushID(static_cast<int>(n));
        ImGui::BeginGroup();
        if (n < mlp_neuron_textures_.size()) {
            Picture("pattern", *mlp_neuron_textures_[n], ic::Image{}, kSide);
        } else {
            // The neuron's weights as a fingerprint; for HOG only the edges it wants to see.
            const ic::MlpClassifier::Layer& first = mlp->Layers().front();
            std::vector<float> weights(first.weights.begin() + static_cast<std::ptrdiff_t>(n * first.inputs),
                                       first.weights.begin() + static_cast<std::ptrdiff_t>((n + 1) * first.inputs));
            if (kind_ == ic::FeatureKind::kHog) {
                for (float& w : weights) {
                    w = std::max(0.0f, w);
                }
            }
            DrawFingerprint("pattern", weights, nullptr, kSide, kResult);
        }
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, kResult);
        ImGui::ProgressBar(fired[n] / strongest, ImVec2(kSide, 8.0f), "");
        ImGui::PopStyleColor();
        ImGui::TextDisabled("%.2f", fired[n]);
        ImGui::EndGroup();
        ImGui::PopID();
    }
    if (!mlp_neuron_textures_.empty()) {
        Legend();
    } else if (kind_ == ic::FeatureKind::kHog) {
        Hint(L("Each picture: the edges this neuron wants to see.", "Кожна картинка - краї, які цей нейрон хоче побачити."));
    }
    const auto silent = static_cast<std::size_t>(std::count(fired.begin(), fired.end(), 0.0f));
    ImGui::TextDisabled(L("%zu of the %zu neurons did not fire at all (0): their patterns are not in your picture.",
                          "%zu з %zu нейронів зовсім не спрацювали (0): їхніх візерунків у вашій картинці немає."),
                        silent, fired.size());
    DetailsBlock("s_mlp_neuron", [this] { PageMlpNeuron(); });
}

void ExplainPanel::PageMlpOutputSimple() {
    Headline(L("The output neurons, one per class, add up the signals of the neurons that fired, each with its own weights. That gives "
               "every class its points.",
               "Вихідні нейрони, по одному на клас, складають сигнали нейронів, що спрацювали, кожен зі своїми вагами. Так кожен "
               "клас отримує свої бали."));
    ValueBars("s_mlp_scores", mlp_logits_, false);
    AnswerLine();
    DetailsBlock("s_mlp_output", [this] { PageMlpOutput(); });
}

void ExplainPanel::PageMlpProbabilitiesSimple() {
    Headline(L("The points are turned into percentages that add up to 100%.", "Бали перетворюють на відсотки, що разом дають 100%."));
    ValueBars("s_mlp_probabilities", prediction_.scores, true);
    AnswerLine();
    DetailsBlock("s_mlp_probabilities_detail", [this] { PageMlpProbabilities(); });
}

// --- CNN ------------------------------------------------------------------------------------------------

void ExplainPanel::PageCnnShapeSimple() {
    if (cnn_trace_.output.empty() || first_map_textures_.empty() || second_map_textures_.empty()) {
        Note({"This image does not match the input the network was built for.", "Це зображення не відповідає входу, під який побудовано мережу."});
        return;
    }
    Headline(L("The picture passes through filters twice, getting smaller each time; at the end ordinary neurons give the answer.",
               "Картинка двічі проходить крізь фільтри, щоразу стаючи меншою; наприкінці звичайні нейрони дають відповідь."));
    const auto f = static_cast<std::size_t>(example_filter_);
    const auto g = static_cast<std::size_t>(second_filter_);
    constexpr float kSide = 92.0f;
    Card("s_cnn_in", prepared_texture_, prepared_, kSide, L("picture", "картинка"), kYours,
         Format("%d x %d", cnn_trace_.size, cnn_trace_.size).c_str());
    Arrow(kSide);
    Card("s_cnn_1", *first_map_textures_[f], ic::Image{}, kSide, L("filters 1", "фільтри 1"), kResult,
         Format(L("%zu maps %dx%d", "%zu карт %dx%d"), first_map_textures_.size(), cnn_trace_.size, cnn_trace_.size).c_str());
    Arrow(kSide);
    Card("s_cnn_p1", *pool_map_textures_[f], ic::Image{}, kSide, L("smaller", "менше"), kResult,
         Format("%dx%d", cnn_trace_.half, cnn_trace_.half).c_str());
    Arrow(kSide);
    Card("s_cnn_2", *second_map_textures_[g], ic::Image{}, kSide, L("filters 2", "фільтри 2"), kResult,
         Format(L("%zu maps %dx%d", "%zu карт %dx%d"), second_map_textures_.size(), cnn_trace_.half, cnn_trace_.half).c_str());
    Arrow(kSide);
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, kSide * 0.3f));
    Big(ClassName(prediction_.label), kResult);
    ImGui::TextDisabled(L("from %zu numbers", "з %zu чисел"), cnn_trace_.pool_second.size());
    ImGui::EndGroup();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("Under each step one map is shown as an example. Nobody told the network what to look for: every filter was "
                             "learned in training.",
                             "На кожному кроці для прикладу показано одну карту. Ніхто не казав мережі, що шукати: кожен фільтр вона "
                             "вивчила сама під час навчання."));
    ImGui::PopTextWrapPos();
    DetailsBlock("s_cnn_shape", [this] { PageCnnShape(); });
}

void ExplainPanel::PageCnnFilterSimple() {
    if (cnn_trace_.output.empty() || filter_textures_.empty()) {
        return;
    }
    Headline(L("A filter is a small 3x3 stencil. It is laid on every dot of the picture, and where its pattern matches, its map lights up. "
               "Click a map below to pick another filter.",
               "Фільтр - маленький трафарет 3x3. Його прикладають до кожної крапки картинки, і там, де його візерунок збігається, на "
               "карті світло. Клацніть карту нижче, щоб обрати інший фільтр."));
    const auto f = static_cast<std::size_t>(example_filter_);
    constexpr float kSide = 150.0f;
    Card("s_cnn_filter", *filter_textures_[f], ic::Image{}, 90.0f, Format(L("filter %zu", "фільтр %zu"), f + 1).c_str(), kTheirs,
         L("red adds, blue subtracts", "червоне додає, синє віднімає"));
    Arrow(kSide);
    Card("s_cnn_image", prepared_texture_, prepared_, kSide, L("your picture", "ваша картинка"), kYours);
    Arrow(kSide);
    Card("s_cnn_map", *first_map_textures_[f], ic::Image{}, kSide, L("where it matched", "де збіглося"), kResult,
         L("bright: found", "світле - знайдено"));
    ImGui::Spacing();
    for (std::size_t i = 0; i < first_map_textures_.size(); ++i) {
        if (i > 0) {
            NextInRow(48.0f);
        }
        ImGui::PushID(static_cast<int>(i));
        const ImVec4 box = Picture("pick", *first_map_textures_[i], ic::Image{}, 48.0f);
        if (ImGui::IsItemClicked()) {
            example_filter_ = static_cast<int>(i);
        }
        if (i == f) {
            ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y - 2.0f), ImVec2(box.x + box.z + 2.0f, box.y + box.w + 2.0f),
                                                IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);
        }
        ImGui::PopID();
    }
    DetailsBlock("s_cnn_filter_detail", [this] { PageCnnFilter(); });
}

void ExplainPanel::PageCnnFirstMapsSimple() {
    Headline(Format(L("All %zu filters of the first layer and what each found on your picture: some find edges of one direction, some "
                      "the stroke itself, some the background.",
                      "Усі %zu фільтрів першого шару і що кожен знайшов на вашій картинці: одні - краї певного напрямку, інші - саму "
                      "риску, ще інші - тло."),
                    first_map_textures_.size())
                 .c_str());
    HidePlain(true);
    PageCnnFirstMaps();
    HidePlain(false);
}

void ExplainPanel::PageCnnPoolingSimple() {
    if (cnn_trace_.output.empty() || pool_map_textures_.empty()) {
        return;
    }
    Headline(L("Every map is made half as wide and high: of every 2x2 square only the strongest is kept. The finds stay, and there are 4 "
               "times fewer numbers.",
               "Кожну карту зменшують удвічі в ширину й висоту: з кожного квадрата 2x2 лишають найсильніше. Знахідки лишаються, а "
               "чисел учетверо менше."));
    const auto f = static_cast<std::size_t>(example_filter_);
    constexpr float kSide = 170.0f;
    Card("s_pool_before", *first_map_textures_[f], ic::Image{}, kSide, L("before", "до"), kYours,
         Format("%d x %d", cnn_trace_.size, cnn_trace_.size).c_str());
    Arrow(kSide);
    Card("s_pool_after", *pool_map_textures_[f], ic::Image{}, kSide, L("after", "після"), kResult,
         Format("%d x %d", cnn_trace_.half, cnn_trace_.half).c_str());
    DetailsBlock("s_cnn_pooling", [this] { PageCnnPooling(); });
}

void ExplainPanel::PageCnnSecondMapsSimple() {
    if (cnn_trace_.output.empty()) {
        return;
    }
    Headline(L("The second layer looks at all the maps of the first one at once and looks for combinations of strokes: corners, arcs, "
               "loops. Its maps:",
               "Другий шар дивиться одразу на всі карти першого й шукає поєднання рисок: кути, дуги, петлі. Його карти:"));
    for (std::size_t i = 0; i < second_map_textures_.size(); ++i) {
        if (i > 0) {
            NextInRow(60.0f);
        }
        ImGui::PushID(static_cast<int>(i));
        const ImVec4 box = Picture("map", *second_map_textures_[i], ic::Image{}, 60.0f);
        if (ImGui::IsItemClicked()) {
            second_filter_ = static_cast<int>(i);
        }
        if (static_cast<int>(i) == second_filter_) {
            ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y - 2.0f), ImVec2(box.x + box.z + 2.0f, box.y + box.w + 2.0f),
                                                IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.0f);
        }
        ImGui::PopID();
    }
    DetailsBlock("s_cnn_second", [this] { PageCnnSecondMaps(); });
}

void ExplainPanel::PageCnnDenseSimple() {
    Headline(Format(L("The last maps are laid out in one row of %zu numbers, and ordinary neurons, as in an MLP, make the points of every "
                      "class out of them.",
                      "Останні карти викладають в один ряд із %zu чисел, і звичайні нейрони, як у MLP, складають з них бали кожного "
                      "класу."),
                    cnn_trace_.pool_second.size())
                 .c_str());
    ValueBars("s_cnn_scores", cnn_logits_, false);
    AnswerLine();
    DetailsBlock("s_cnn_dense", [this] { PageCnnDense(); });
}

void ExplainPanel::PageCnnProbabilitiesSimple() {
    Headline(L("The points are turned into percentages that add up to 100%.", "Бали перетворюють на відсотки, що разом дають 100%."));
    ValueBars("s_cnn_probabilities", prediction_.scores, true);
    AnswerLine();
    DetailsBlock("s_cnn_probabilities_detail", [this] { PageCnnProbabilities(); });
}

}  // namespace gui
