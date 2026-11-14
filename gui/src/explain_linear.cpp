// Softmax regression and the linear SVM, step by step on the image being explained: the
// weights each class learned, weight times pixel at every place, the scores, and how the
// scores become the answer. Also the softmax table the networks end with.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

constexpr std::size_t kListed = 8;

const ic::Text kWeightsText = {
    "This model is very simple. For every class (every answer it can give) it picked, during "
    "training, one number for every number of the image. These numbers are called weights. A "
    "weight says how a place votes for the class: a positive weight (red in the pictures) means "
    "\"a bright pixel here is typical of this class\" and adds to its score; a negative one (blue) "
    "means \"here this class should be dark\" and takes away. Drawn as a picture, the weights show "
    "the shape the model expects for each class. The weights are everything the model remembers.",
    "Ця модель дуже проста. Для кожного класу (кожної відповіді, яку вона може дати) вона під час "
    "навчання підібрала по одному числу на кожне число зображення. Ці числа називають вагами. Вага "
    "каже, як місце «голосує» за клас: додатна вага (червона на картинках) означає «світлий піксель "
    "тут типовий для цього класу» і додає йому балів; від'ємна (синя) - «тут у цього класу має бути "
    "темно» і забирає. Якщо намалювати ваги як картинку, видно, яку форму модель чекає для кожного "
    "класу. Ваги - це все, що модель пам'ятає."};
const ic::Text kProductsText = {
    "Now the model looks at your image. At every place it multiplies the brightness of the pixel "
    "(0 is black, 1 is white) by the weight of that place. A black pixel gives 0 whatever the "
    "weight, so only the places where the image has something count. Each product is a small "
    "contribution to the class's score: plus helps the class, minus hurts it.",
    "Тепер модель дивиться на ваше зображення. У кожному місці вона множить яскравість пікселя "
    "(0 - чорний, 1 - білий) на вагу цього місця. Чорний піксель дає 0, хоч яка вага, тож важать "
    "лише місця, де на зображенні щось є. Кожен добуток - маленький внесок у бал класу: плюс "
    "допомагає класу, мінус шкодить."};
const ic::Text kScoresText = {
    "All the contributions of one class are added up, and one more learned number is added to "
    "the sum: the bias b. It does not depend on the image; it is the model's starting attitude to "
    "the class. The result is the class's score z. Every class gets its own score, each from its "
    "own weights. The higher the score, the more the image looks like that class to the model.",
    "Усі внески одного класу додаються, і до суми додається ще одне вивчене число - зсув b. Він не "
    "залежить від зображення: це «початкове ставлення» моделі до класу. Виходить бал класу z. "
    "Кожен клас отримує свій бал, кожен зі своїми вагами. Що вищий бал, то більше зображення "
    "схоже для моделі на цей клас."};
const ic::Text kSoftmaxText = {
    "Scores can be any numbers, even negative ones. To turn them into probabilities (shares from "
    "0 to 100% that add up to 100%) the model does two things. It raises the number e = 2.718 to "
    "the power of each score: that makes every value positive and makes a higher score much "
    "bigger. Then it divides each result by the sum of all of them.",
    "Бали можуть бути будь-якими числами, навіть від'ємними. Щоб перетворити їх на ймовірності "
    "(частки від 0 до 100%, що разом дають 100%), модель робить дві речі. Підносить число "
    "e = 2.718 у степінь кожного бала: так усе стає додатним, а більший бал стає набагато "
    "більшим. Потім ділить кожен результат на суму всіх."};
const ic::Text kSvmAnswerText = {
    "An SVM gives no probabilities. It simply takes the class with the highest score. The gap "
    "between the highest and the second score is the margin: the larger it is, the surer the "
    "decision. During training the SVM tried to keep this gap at least 1 for every training image.",
    "SVM не рахує ймовірностей. Він просто бере клас із найбільшим балом. Різниця між найбільшим і "
    "другим балом - запас: що він більший, то впевненіше рішення. Під час навчання SVM намагався, "
    "щоб для кожного навчального зображення цей запас був не менший за 1."};

void Legend() {
    ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.40f, 1.0f), "%s", L("red: plus", "червоне - плюс"));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextColored(ImVec4(0.45f, 0.60f, 1.0f, 1.0f), "%s", L("blue: minus", "синє - мінус"));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextDisabled("%s", L("grey: about zero", "сіре - близько нуля"));
}

// A big operator between the pictures of a picture equation.
void Operator(const char* text, float side) {
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, side * 0.4f));
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.6f);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
    ImGui::EndGroup();
    ImGui::SameLine();
}

}  // namespace

std::vector<float> ExplainPanel::VisibleWeights(std::vector<float> weights) const {
    // Linear models fold their standardisation into the weights, which divides by each
    // pixel's spread: a pixel that is black in every training image ends up with a huge
    // weight that never adds anything, and those few saturate the whole picture's scale.
    if (kind_ == ic::FeatureKind::kRawPixels && train_spread_.size() == weights.size()) {
        for (std::size_t f = 0; f < weights.size(); ++f) {
            if (train_spread_[f] < 0.02f) {
                weights[f] = 0.0f;
            }
        }
    }
    return weights;
}

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildLinear() {
    linear_class_textures_.clear();
    const ic::Classifier* model = active_.Model().get();
    const auto* softmax = dynamic_cast<const ic::SoftmaxClassifier*>(model);
    const auto* svm = dynamic_cast<const ic::SvmClassifier*>(model);
    if (softmax == nullptr && svm == nullptr) {
        return;
    }
    const std::vector<float>& bias = softmax != nullptr ? softmax->Bias() : svm->Bias();
    linear_scores_.clear();
    for (std::size_t c = 0; c < prediction_.scores.size(); ++c) {
        const std::vector<float> share = ic::LinearContributions(*model, features_, c);
        linear_scores_.push_back(std::accumulate(share.begin(), share.end(), 0.0f) + (c < bias.size() ? bias[c] : 0.0f));
    }
    BuildTrainingRows();
    if (kind_ == ic::FeatureKind::kRawPixels) {
        for (std::size_t c = 0; c < prediction_.scores.size(); ++c) {
            auto texture = std::make_unique<Texture>();
            texture->Upload(ic::WeightsToHeatmap(VisibleWeights(ic::ClassWeights(*model, c)), spec_.size, spec_.Channels()));
            linear_class_textures_.push_back(std::move(texture));
        }
    }
    SetLinearClass(prediction_.label);
    // Start on the place that added most to the answer.
    linear_feature_ = contributions_.empty()
                          ? 0
                          : static_cast<std::size_t>(std::max_element(contributions_.begin(), contributions_.end()) -
                                                     contributions_.begin());
}

void ExplainPanel::SetLinearClass(int label) {
    if (label < 0 || static_cast<std::size_t>(label) >= prediction_.scores.size()) {
        return;
    }
    linear_class_ = label;
    const ic::Classifier& model = *active_.Model();
    contributions_ = ic::LinearContributions(model, features_, static_cast<std::size_t>(label));
    strongest_ = Strongest(contributions_, kListed);
    if (kind_ == ic::FeatureKind::kRawPixels && !contributions_.empty()) {
        evidence_texture_.Upload(ic::WeightsToHeatmap(contributions_, spec_.size, spec_.Channels()));
        weights_texture_.Upload(ic::WeightsToHeatmap(VisibleWeights(ic::ClassWeights(model, static_cast<std::size_t>(label))),
                                                     spec_.size, spec_.Channels()));
    }
}

void ExplainPanel::LinearClassPicker() {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(L("Class shown (* is the model's answer):", "Показаний клас (* - відповідь моделі):"));
    int selected = linear_class_;
    if (ClassButtons("linear_class", active_.ClassNames(), &selected, prediction_.label)) {
        SetLinearClass(selected);
    }
}

// --- Linear 1: the weights -----------------------------------------------------------------

void ExplainPanel::PageLinearWeights() {
    Plain(kWeightsText);
    const ic::Classifier& model = *active_.Model();
    const std::size_t columns = features_.size();
    const std::vector<float> weights = ic::ClassWeights(model, static_cast<std::size_t>(linear_class_));
    if (weights.size() != columns) {
        return;
    }
    char text[1024];

    if (!linear_class_textures_.empty()) {
        Section(L("The weights of every class, as pictures (click one)", "Ваги кожного класу картинками (клацніть одну)"));
        Legend();
        Note({"Places that are black in every training image are shown grey: whatever their weight, they never add "
              "anything.",
              "Місця, які в усіх навчальних зображеннях чорні, показано сірим: хоч яка в них вага, вони ніколи нічого "
              "не додають."});
        for (std::size_t c = 0; c < linear_class_textures_.size(); ++c) {
            if (c > 0) {
                NextInRow(76.0f);
            }
            ImGui::BeginGroup();
            ImGui::PushID(static_cast<int>(c));
            const ImVec4 box = Picture("class_weights", *linear_class_textures_[c], ic::Image{}, 76.0f);
            if (ImGui::IsItemClicked()) {
                SetLinearClass(static_cast<int>(c));
            }
            if (static_cast<int>(c) == linear_class_) {
                ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 3.0f, box.y - 3.0f),
                                                    ImVec2(box.x + box.z + 3.0f, box.y + box.w + 3.0f),
                                                    IM_COL32(255, 210, 60, 255), 0.0f, 0, 2.5f);
            }
            ImGui::PopID();
            ImGui::TextColored(static_cast<int>(c) == prediction_.label ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled),
                               "%s%s", ClassName(static_cast<int>(c)), static_cast<int>(c) == prediction_.label ? " *" : "");
            ImGui::EndGroup();
        }
    } else {
        Section(L("Which class", "Який клас"));
        LinearClassPicker();
    }

    std::snprintf(text, sizeof(text), L("One place, all classes (class %s framed)", "Одне місце, усі класи (клас %s у рамці)"),
                  ClassName(linear_class_));
    Section(text);
    const bool placed = ic::FeatureLocation(*kind_, linear_feature_, spec_).has_value();
    if (placed) {
        ImGui::BeginGroup();
        FeaturePicker("linear_pick1", kind_ == ic::FeatureKind::kRawPixels ? weights_texture_ : prepared_texture_,
                      kind_ == ic::FeatureKind::kRawPixels ? ic::Image{} : prepared_, 200.0f, weights, &linear_feature_);
        std::snprintf(text, sizeof(text), L("weights of %s; click a place", "ваги класу %s; клацніть місце"),
                      ClassName(linear_class_));
        ImGui::TextDisabled("%s", text);
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    const std::size_t f = std::min(linear_feature_, columns - 1);
    std::snprintf(text, sizeof(text), L("Number %zu of %zu: %s", "Число %zu з %zu: %s"), f + 1, columns,
                  LocalFeature(*kind_, f, spec_).c_str());
    ImGui::TextUnformatted(text);
    ImGui::TextDisabled("%s", L("Its weight in every class:", "Його вага в кожному класі:"));
    std::vector<std::size_t> order(prediction_.scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<float> at(order.size());
    float largest = 1e-6f;
    for (std::size_t c : order) {
        at[c] = ic::ClassWeights(model, c)[f];
        largest = std::max(largest, std::abs(at[c]));
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return at[a] > at[b]; });
    if (ImGui::BeginTable("weight_at", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"), ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn(L("weight", "вага"), ImGuiTableColumnFlags_WidthFixed, 70.0f);
        ImGui::TableSetupColumn("bar", ImGuiTableColumnFlags_WidthFixed, 160.0f);
        for (std::size_t c : order) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const bool shown = static_cast<int>(c) == linear_class_;
            ImGui::TextColored(shown ? kAccent : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s%s", ClassName(static_cast<int>(c)),
                               static_cast<int>(c) == prediction_.label ? " *" : "");
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%+.3f", at[c]);
            ImGui::TableSetColumnIndex(2);
            // A bar from the middle: right for plus, left for minus.
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const float half = 80.0f;
            const float height = ImGui::GetTextLineHeight() * 0.7f;
            ImGui::Dummy(ImVec2(half * 2.0f, ImGui::GetTextLineHeight()));
            const float end = origin.x + half + at[c] / largest * half;
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(std::min(origin.x + half, end), origin.y + 2.0f), ImVec2(std::max(origin.x + half, end), origin.y + 2.0f + height),
                at[c] >= 0.0f ? IM_COL32(240, 100, 90, 255) : IM_COL32(90, 150, 250, 255));
            ImGui::GetWindowDrawList()->AddLine(ImVec2(origin.x + half, origin.y), ImVec2(origin.x + half, origin.y + height + 4.0f),
                                                IM_COL32(160, 160, 180, 160));
        }
        ImGui::EndTable();
    }
    ImGui::EndGroup();
    if (!placed) {
        Note({"Numbers of this kind have no place on the image; the step below lists the weightiest of them.",
              "Такі числа не мають місця на зображенні; найвагоміші з них - у списку на наступному кроці."});
    }

    Section(L("Where the weights come from", "Звідки взялися ваги"));
    std::snprintf(text, sizeof(text),
                  L("%zu classes x %zu numbers = %zu weights, plus %zu biases. They were found during training: the model "
                    "started from zeros and, image after image, nudged every weight a little in the direction that made "
                    "its answers better.",
                    "%zu класів x %zu чисел = %zu ваг, плюс %zu зсувів. Їх знайдено під час навчання: модель почала з "
                    "нулів і, зображення за зображенням, трохи зсувала кожну вагу в той бік, де її відповіді ставали "
                    "кращими."),
                  prediction_.scores.size(), columns, prediction_.scores.size() * columns, prediction_.scores.size());
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    Note({"During training the numbers were first brought to a common scale (standardised); that conversion is "
          "already built into the weights shown, so here they multiply the plain pixel values.",
          "Під час навчання числа спершу зводились до спільного масштабу (стандартизація); цей перерахунок уже "
          "вбудовано в показані ваги, тож тут вони множаться прямо на звичайні значення пікселів."});
}

// --- Linear 2: weight times value ------------------------------------------------------------

void ExplainPanel::PageLinearProducts() {
    Plain(kProductsText);
    if (contributions_.empty()) {
        return;
    }
    const ic::Classifier& model = *active_.Model();
    const std::vector<float> weights = ic::ClassWeights(model, static_cast<std::size_t>(linear_class_));
    LinearClassPicker();
    char text[1024];

    if (kind_ == ic::FeatureKind::kRawPixels) {
        Section(L("As pictures: weights x image = contributions", "Картинками: ваги x зображення = внески"));
        constexpr float kSide = 150.0f;
        ImGui::BeginGroup();
        Picture("linear_w", weights_texture_, ic::Image{}, kSide);
        std::snprintf(text, sizeof(text), L("weights of %s", "ваги %s"), ClassName(linear_class_));
        ImGui::TextDisabled("%s", text);
        ImGui::EndGroup();
        Operator("x", kSide);
        ImGui::BeginGroup();
        FeaturePicker("linear_x", prepared_texture_, prepared_, kSide, contributions_, &linear_feature_);
        ImGui::TextDisabled("%s", L("this image", "це зображення"));
        ImGui::EndGroup();
        Operator("=", kSide);
        ImGui::BeginGroup();
        FeaturePicker("linear_c", evidence_texture_, ic::Image{}, kSide, contributions_, &linear_feature_);
        ImGui::TextDisabled("%s", L("contributions (click a place)", "внески (клацніть місце)"));
        ImGui::EndGroup();
        Legend();
    } else if (kind_ == ic::FeatureKind::kHog) {
        Section(L("Pick a place on the image", "Оберіть місце на зображенні"));
        FeaturePicker("linear_x", prepared_texture_, prepared_, 170.0f, contributions_, &linear_feature_);
    }

    const std::size_t f = std::min(linear_feature_, features_.size() - 1);
    Section(L("One place, worked out", "Одне місце, рахуємо"));
    Formula(L("contribution = w · x", "внесок = w · x"));
    std::snprintf(text, sizeof(text), "%s", LocalFeature(*kind_, f, spec_).c_str());
    Symbols("linear_symbols",
            {{"x", L("the number of the image at this place (for a pixel: its brightness, 0 black ... 1 white)",
                     "число зображення в цьому місці (для пікселя - яскравість, 0 чорний ... 1 білий)"),
              Format("%.3f  (%s)", features_[f], text)},
             {"w", Format(L("the weight of this place for class %s", "вага цього місця для класу %s"), ClassName(linear_class_)),
              Format("%+.3f", weights[f])},
             {"w · x", L("their product: how much this place adds to the class's score",
                         "їхній добуток: скільки це місце додає до бала класу"),
              Format("%+.3f", contributions_[f])}});
    std::snprintf(text, sizeof(text), "%s × %.3f = %+.3f", Bracketed(weights[f], "%+.3f").c_str(), features_[f], contributions_[f]);
    Big(text, contributions_[f] >= 0.0f ? kGood : kBad);
    if (std::abs(features_[f]) < 1e-6f) {
        Note({"The image is black here (x = 0), so whatever the weight, the place adds nothing.",
              "Зображення тут чорне (x = 0), тож хоч яка вага, місце нічого не додає."});
    }

    Section(L("The largest contributions", "Найбільші внески"));
    if (ImGui::BeginTable("linear_top", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("place", "місце"));
        ImGui::TableSetupColumn("x");
        ImGui::TableSetupColumn("w");
        ImGui::TableSetupColumn("w · x");
        ImGui::TableSetupColumn(L("for the class?", "для класу?"));
        ImGui::TableHeadersRow();
        for (std::size_t i : strongest_) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(LocalFeature(*kind_, i, spec_).c_str(), i == linear_feature_, ImGuiSelectableFlags_SpanAllColumns)) {
                linear_feature_ = i;
            }
            ImGui::PopID();
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%.3f", features_[i]);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%+.3f", weights[i]);
            ImGui::TableSetColumnIndex(3);
            ImGui::TextColored(contributions_[i] >= 0.0f ? kGood : kBad, "%+.3f", contributions_[i]);
            ImGui::TableSetColumnIndex(4);
            ImGui::TextDisabled("%s", contributions_[i] >= 0.0f ? L("helps", "допомагає") : L("hurts", "шкодить"));
        }
        ImGui::EndTable();
    }
    double plus = 0.0;
    double minus = 0.0;
    for (float value : contributions_) {
        (value >= 0.0f ? plus : minus) += value;
    }
    std::snprintf(text, sizeof(text),
                  L("All %zu contributions: pluses together %+.3f, minuses together %+.3f, in all %+.3f.",
                    "Усі %zu внесків: плюси разом %+.3f, мінуси разом %+.3f, усього %+.3f."),
                  contributions_.size(), plus, minus, plus + minus);
    ImGui::TextUnformatted(text);
}

// --- Linear 3: the scores ------------------------------------------------------------------

void ExplainPanel::PageLinearScores() {
    Plain(kScoresText);
    const ic::Classifier* model = active_.Model().get();
    const auto* softmax = dynamic_cast<const ic::SoftmaxClassifier*>(model);
    const auto* svm = dynamic_cast<const ic::SvmClassifier*>(model);
    if (linear_scores_.empty() || (softmax == nullptr && svm == nullptr)) {
        return;
    }
    const std::vector<float>& bias = softmax != nullptr ? softmax->Bias() : svm->Bias();
    const auto winner = static_cast<std::size_t>(prediction_.label);
    const std::vector<float> share = ic::LinearContributions(*model, features_, winner);
    const float sum = std::accumulate(share.begin(), share.end(), 0.0f);

    Section(L("The formula", "Формула"));
    Formula("z = w1 · x1 + w2 · x2 + ... + wN · xN + b");
    Symbols("score_symbols",
            {{"N", L("how many numbers the image became", "скільки чисел стало із зображення"), Format("%zu", features_.size())},
             {"x1 ... xN", L("the numbers of this image", "числа цього зображення"), ""},
             {"w1 ... wN", L("the class's weights (step 1)", "ваги класу (крок 1)"), ""},
             {"w · x", L("the contributions (step 2), all added up", "внески (крок 2), усі додані"),
              Format(L("%+.3f for %s", "%+.3f для %s"), sum, ClassName(prediction_.label))},
             {"b", L("the class's bias: a learned number that does not depend on the image",
                     "зсув класу: вивчене число, яке не залежить від зображення"),
              Format(L("%+.3f for %s", "%+.3f для %s"), winner < bias.size() ? bias[winner] : 0.0f, ClassName(prediction_.label))},
             {"z", L("the class's score", "бал класу"), Format(L("%+.3f for %s", "%+.3f для %s"), linear_scores_[winner], ClassName(prediction_.label))}});

    Section(L("Every class", "Кожен клас"));
    std::vector<std::size_t> order(linear_scores_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return linear_scores_[a] > linear_scores_[b]; });
    const float top = linear_scores_[order.front()];
    const float bottom = linear_scores_[order.back()];
    bool agrees = true;
    if (ImGui::BeginTable("linear_scores", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        ImGui::TableSetupColumn(L("sum of w · x", "сума w · x"));
        ImGui::TableSetupColumn(L("+ bias b", "+ зсув b"));
        ImGui::TableSetupColumn(L("= score z", "= бал z"));
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 140.0f);
        ImGui::TableHeadersRow();
        for (std::size_t c : order) {
            const float b = c < bias.size() ? bias[c] : 0.0f;
            if (svm != nullptr) {
                agrees = agrees && std::abs(linear_scores_[c] - prediction_.scores[c]) <= 1e-3f * (1.0f + std::abs(linear_scores_[c]));
            }
            const bool answer = static_cast<int>(c) == prediction_.label;
            const ImVec4 colour = answer ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(colour, "%s%s", ClassName(static_cast<int>(c)),
                               static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%+.3f", linear_scores_[c] - b);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%+.3f", b);
            ImGui::TableSetColumnIndex(3);
            ImGui::TextColored(colour, "%+.3f", linear_scores_[c]);
            ImGui::TableSetColumnIndex(4);
            ImGui::ProgressBar(top > bottom ? (linear_scores_[c] - bottom) / (top - bottom) : 1.0f,
                               ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.7f), "");
        }
        ImGui::EndTable();
    }
    char text[1024];
    std::snprintf(text, sizeof(text), L("Highest score: %s, %+.3f", "Найвищий бал: %s, %+.3f"), ClassName(static_cast<int>(order.front())), top);
    Big(text, kGood);
    if (svm != nullptr) {
        Verdict(agrees, agrees ? L("Every score counted here matches the one the model returned.",
                                   "Кожен порахований тут бал збігається з тим, що повернула модель.")
                               : L("The scores counted here differ from the model's.", "Пораховані тут бали відрізняються від модельних."));
    } else {
        Note({"Softmax does not hand out its scores, only probabilities: the next step turns these scores into "
              "probabilities and checks them against the model's.",
              "Softmax не віддає балів, лише ймовірності: наступний крок перетворює ці бали на ймовірності й звіряє "
              "їх із модельними."});
    }
}

// --- Linear 4: the answer ------------------------------------------------------------------

void ExplainPanel::SoftmaxWorked(const std::vector<float>& logits, const std::vector<float>* model_probabilities) {
    if (logits.empty()) {
        return;
    }
    Section(L("The formula", "Формула"));
    Formula("p = e^z / ( e^z1 + e^z2 + ... + e^zK )");
    Symbols("softmax_symbols",
            {{"z", L("the score of a class (previous step)", "бал класу (попередній крок)"), ""},
             {"e", L("a fixed number, about 2.718", "стале число, приблизно 2.718"), "2.718"},
             {"e^z", L("e raised to the power z: e multiplied by itself z times; grows very fast as z grows",
                       "e у степені z: e, помножене саме на себе z разів; дуже швидко росте зі зростанням z"), ""},
             {"K", L("how many classes there are", "скільки є класів"), Format("%zu", logits.size())},
             {"p", L("the probability of the class, from 0 to 1 (0% to 100%)", "ймовірність класу, від 0 до 1 (від 0% до 100%)"), ""}});
    Note({"To avoid gigantic numbers, the largest score is first subtracted from every score. Each e^z then shrinks "
          "by the same factor, so the fractions, and the answer, stay exactly the same.",
          "Щоб не мати справи з гігантськими числами, від кожного бала спершу віднімають найбільший. Тоді кожне e^z "
          "зменшується в однакову кількість разів, тож дроби, а з ними й відповідь, лишаються точно такими самими."});

    Section(L("Every class", "Кожен клас"));
    std::vector<std::size_t> order(logits.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
    const float top = logits[order.front()];
    double total = 0.0;
    for (float z : logits) {
        total += std::exp(static_cast<double>(z - top));
    }
    const bool check = model_probabilities != nullptr && model_probabilities->size() == logits.size();
    bool agrees = true;
    if (ImGui::BeginTable("softmax", check ? 6 : 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        ImGui::TableSetupColumn(L("score z", "бал z"));
        ImGui::TableSetupColumn(L("z − largest", "z − найбільший"));
        ImGui::TableSetupColumn(L("e^(z − largest)", "e^(z − найбільший)"));
        ImGui::TableSetupColumn(L("p = that / sum", "p = це / сума"));
        if (check) {
            ImGui::TableSetupColumn(L("the model's p", "p моделі"));
        }
        ImGui::TableHeadersRow();
        for (std::size_t c : order) {
            const double power = std::exp(static_cast<double>(logits[c] - top));
            const double p = power / total;
            const bool answer = static_cast<int>(c) == prediction_.label;
            const ImVec4 colour = answer ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(colour, "%s%s", ClassName(static_cast<int>(c)),
                               static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%+.3f", logits[c]);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%+.3f", logits[c] - top);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text(power < 1e-4 ? "%.2e" : "%.4f", power);
            ImGui::TableSetColumnIndex(4);
            ImGui::TextColored(colour, p < 1e-4 ? "%.2e" : "%.2f%%", p < 1e-4 ? p : p * 100.0);
            if (check) {
                const float model_p = (*model_probabilities)[c];
                agrees = agrees && std::abs(model_p - static_cast<float>(p)) <= 1e-3f;
                ImGui::TableSetColumnIndex(5);
                ImGui::TextColored(kAccent, model_p < 1e-4f ? "%.2e" : "%.2f%%", model_p < 1e-4f ? model_p : model_p * 100.0f);
            }
        }
        ImGui::EndTable();
    }
    ImGui::Text(L("sum of the column e^(z − largest) = %.4f", "сума стовпця e^(z − найбільший) = %.4f"), total);
    if (check) {
        Verdict(agrees, agrees ? L("Every probability counted here matches the one the model returned.",
                                   "Кожна порахована тут ймовірність збігається з тією, що повернула модель.")
                               : L("The probabilities counted here differ from the model's.",
                                   "Пораховані тут ймовірності відрізняються від модельних."));
    }
    char text[1024];
    const double best = 1.0 / total;
    std::snprintf(text, sizeof(text), L("Answer: %s, probability %.1f%%", "Відповідь: %s, ймовірність %.1f%%"),
                  ClassName(static_cast<int>(order.front())), best * 100.0);
    Big(text, kGood);
}

void ExplainPanel::PageLinearAnswer() {
    const ic::Classifier* model = active_.Model().get();
    if (dynamic_cast<const ic::SoftmaxClassifier*>(model) != nullptr) {
        Plain(kSoftmaxText);
        SoftmaxWorked(linear_scores_, &prediction_.scores);
        return;
    }
    Plain(kSvmAnswerText);
    if (linear_scores_.size() < 2) {
        return;
    }
    std::vector<std::size_t> order(linear_scores_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return linear_scores_[a] > linear_scores_[b]; });
    const float first = linear_scores_[order[0]];
    const float second = linear_scores_[order[1]];
    Section(L("The formula", "Формула"));
    Formula(L("answer = the class with the largest z;   margin = z(first) − z(second)",
              "відповідь = клас із найбільшим z;   запас = z(перший) − z(другий)"));
    Symbols("svm_symbols",
            {{L("z(first)", "z(перший)"), L("the highest score", "найвищий бал"),
              Format("%+.3f  (%s)", first, ClassName(static_cast<int>(order[0])))},
             {L("z(second)", "z(другий)"), L("the second highest", "другий за величиною"),
              Format("%+.3f  (%s)", second, ClassName(static_cast<int>(order[1])))},
             {L("margin", "запас"), L("how far ahead the answer is", "наскільки відповідь попереду"), Format("%.3f", first - second)}});
    Section(L("Result", "Результат"));
    char text[1024];
    std::snprintf(text, sizeof(text), L("Answer: %s, ahead of %s by %.3f", "Відповідь: %s, попереду %s на %.3f"),
                  ClassName(static_cast<int>(order[0])), ClassName(static_cast<int>(order[1])), first - second);
    Big(text, kGood);
    if (first - second < 1.0f) {
        Note({"The margin is under 1: during training the SVM wanted at least 1, so for it this is an uncertain image.",
              "Запас менший за 1: під час навчання SVM хотів щонайменше 1, тож для нього це непевне зображення."});
    } else {
        Note({"The margin is at least 1, as the SVM tried to make it for the training images: a confident answer.",
              "Запас не менший за 1, як SVM намагався зробити для навчальних зображень: впевнена відповідь."});
    }
}

}  // namespace gui
