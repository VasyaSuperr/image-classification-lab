// The decision tree and the random forest, step by step on the image being explained:
// the path of questions, each question with why it was chosen, the leaf, and how the
// forest puts its trees' answers together.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/tree.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

const ImVec4 kYes(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kNo(0.98f, 0.65f, 0.25f, 1.0f);

const ic::Text kTreePathText = {
    "A decision tree works like the game \"yes or no\". It asks a question about one number of the "
    "image, for example \"is the pixel at this place at most this bright?\", and the answer decides "
    "which question comes next. When the questions run out, the tree has reached a leaf, and the "
    "leaf holds the answer. The tree made up its questions itself, during training. Below is the "
    "whole path this image took; click a row to look at that question closely.",
    "Дерево рішень працює як гра «так чи ні». Воно ставить запитання про одне число зображення, "
    "наприклад «чи піксель у цьому місці не яскравіший за стільки?», і відповідь визначає, яке "
    "запитання буде наступним. Коли запитання закінчуються, дерево доходить до листка, а в листку "
    "записано відповідь. Свої запитання дерево придумало саме, під час навчання. Нижче - весь шлях "
    "цього зображення; клацніть рядок, щоб розглянути запитання ближче."};
const ic::Text kQuestionText = {
    "The tree looks at one number of the image (framed in blue; the yellow frames are the places "
    "of the earlier questions) and compares it with a threshold it learned. Not more than the "
    "threshold: \"yes\", go left. More: \"no\", go right.",
    "Дерево дивиться на одне число зображення (у синій рамці; жовті рамки - місця попередніх "
    "запитань) і порівнює його з порогом, який воно вивчило. Не більше за поріг - «так», ідемо "
    "ліворуч. Більше - «ні», ідемо праворуч."};
const ic::Text kWhyText = {
    "Why this question? During training the tree tried every number and every possible threshold, "
    "and kept the question that sorted the training images best: after it, each branch should hold "
    "images of as few classes as possible. How mixed a group is, is measured by one number, the "
    "impurity: 0 when all images are of one class, larger the more mixed they are.",
    "Чому саме це запитання? Під час навчання дерево перепробувало кожне число й кожен можливий "
    "поріг і залишило те запитання, яке найкраще розсортувало навчальні зображення: щоб після "
    "нього в кожній гілці були зображення якомога меншої кількості класів. Наскільки група "
    "перемішана, міряють одним числом - нечистотою: 0, коли всі зображення одного класу, і більше, "
    "що сильніше вони перемішані."};
const ic::Text kLeafText = {
    "The questions have led to a leaf. During training, some training images ended up in this "
    "same leaf; the leaf remembers which classes they were. The class with the largest share is "
    "the answer, and the share is how sure the tree is.",
    "Запитання привели до листка. Під час навчання в цей самий листок потрапили деякі навчальні "
    "зображення; листок пам'ятає, яких вони були класів. Клас із найбільшою часткою - відповідь, а "
    "частка показує, наскільки дерево впевнене."};
const ic::Text kForestVotesText = {
    "A random forest is many decision trees. Each tree learned from its own random selection of the "
    "training images, and at every question it could choose only from a random part of the numbers. "
    "So the trees came out different and make different mistakes. Each tree answers this image on its "
    "own; one square per tree, coloured by its answer. Click a square to follow that tree.",
    "Випадковий ліс - це багато дерев рішень. Кожне дерево вчилось на своїй випадковій вибірці "
    "навчальних зображень, а на кожному запитанні могло вибирати лише з випадкової частини чисел. "
    "Тому дерева вийшли різними й помиляються по-різному. Кожне дерево відповідає на це зображення "
    "саме; один квадрат на дерево, колір - його відповідь. Клацніть квадрат, щоб пройти це дерево."};
const ic::Text kForestTreeText = {
    "Any tree of the forest can be followed, just like a single decision tree: its questions to "
    "this image and the leaf it reached. Click a question to look at it closely.",
    "Будь-яке дерево лісу можна пройти так само, як окреме дерево рішень: його запитання до цього "
    "зображення й листок, до якого воно дійшло. Клацніть запитання, щоб розглянути його ближче."};
const ic::Text kForestAverageText = {
    "The forest does not just count votes. Every tree gives the shares of its leaf (for example 80% "
    "\"7\", 20% \"1\"), and the forest averages these shares over all trees. The class with the "
    "largest average is the answer. A tree that is unsure counts for less than one that is sure.",
    "Ліс не просто рахує голоси. Кожне дерево дає частки свого листка (наприклад, 80% «7», 20% «1»), "
    "а ліс усереднює ці частки по всіх деревах. Клас із найбільшим середнім - відповідь. Непевне "
    "дерево важить менше, ніж упевнене."};

float Impurity(const std::vector<float>& shares, ic::SplitCriterion criterion) {
    float sum = 0.0f;
    for (float p : shares) {
        if (p <= 0.0f) {
            continue;
        }
        sum += criterion == ic::SplitCriterion::kEntropy ? -p * std::log2(p) : p * p;
    }
    return criterion == ic::SplitCriterion::kEntropy ? sum : 1.0f - sum;
}

// The impurity written out with this group's own shares, the largest terms first.
std::string ImpurityWorked(const std::vector<float>& shares, ic::SplitCriterion criterion) {
    std::vector<std::size_t> order(shares.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return shares[a] > shares[b]; });
    std::string text = criterion == ic::SplitCriterion::kEntropy ? "−(" : "1 − (";
    int shown = 0;
    for (std::size_t c : order) {
        if (shares[c] <= 0.0f) {
            break;
        }
        if (shown == 3) {
            text += " + ...";
            break;
        }
        if (shown > 0) {
            text += " + ";
        }
        text += criterion == ic::SplitCriterion::kEntropy ? Format("%.2f·log2 %.2f", shares[c], shares[c])
                                                          : Format("%.2f²", shares[c]);
        ++shown;
    }
    return text + Format(") = %.3f", Impurity(shares, criterion));
}

// A number line from low to high: "yes" up to the threshold, "no" beyond it, and this
// image's value marked.
void ThresholdLine(float low, float high, float threshold, float value, float width) {
    const float height = 16.0f;
    const float labels = ImGui::GetTextLineHeightWithSpacing();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, height + labels * 2.0f + 6.0f));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto to_x = [&](float v) { return origin.x + (std::clamp(v, low, high) - low) / std::max(high - low, 1e-6f) * width; };
    const float top = origin.y + labels;
    const float split = to_x(threshold);
    draw->AddRectFilled(ImVec2(origin.x, top), ImVec2(split, top + height), ImGui::GetColorU32(ImVec4(kYes.x, kYes.y, kYes.z, 0.35f)));
    draw->AddRectFilled(ImVec2(split, top), ImVec2(origin.x + width, top + height), ImGui::GetColorU32(ImVec4(kNo.x, kNo.y, kNo.z, 0.35f)));
    // Each side is labelled inside its part of the bar where the label fits; the legend
    // under the line says the same for a part too narrow to hold it.
    const char* yes = L("yes", "так");
    const char* no = L("no", "ні");
    if (split - origin.x > ImGui::CalcTextSize(yes).x + 8.0f) {
        draw->AddText(ImVec2(origin.x + 4.0f, top + 1.0f), ImGui::GetColorU32(kYes), yes);
    }
    if (origin.x + width - split > ImGui::CalcTextSize(no).x + 8.0f) {
        draw->AddText(ImVec2(origin.x + width - ImGui::CalcTextSize(no).x - 4.0f, top + 1.0f), ImGui::GetColorU32(kNo), no);
    }
    draw->AddLine(ImVec2(split, top - 4.0f), ImVec2(split, top + height + 4.0f), IM_COL32(230, 230, 240, 255), 2.0f);
    const std::string threshold_text = Format(L("threshold %.3f", "поріг %.3f"), threshold);
    const float threshold_width = ImGui::CalcTextSize(threshold_text.c_str()).x;
    draw->AddText(ImVec2(std::clamp(split - threshold_width * 0.5f, origin.x, origin.x + width - threshold_width), origin.y),
                  IM_COL32(230, 230, 240, 255), threshold_text.c_str());
    const float at = to_x(value);
    const ImU32 marker = IM_COL32(255, 210, 60, 255);
    draw->AddTriangleFilled(ImVec2(at, top + height + 2.0f), ImVec2(at - 6.0f, top + height + 12.0f), ImVec2(at + 6.0f, top + height + 12.0f), marker);
    const std::string value_text = Format(L("here %.3f", "тут %.3f"), value);
    const float value_width = ImGui::CalcTextSize(value_text.c_str()).x;
    draw->AddText(ImVec2(std::clamp(at - value_width * 0.5f, origin.x, origin.x + width - value_width), top + height + 13.0f), marker,
                  value_text.c_str());
    ImGui::TextColored(kYes, "%s", L("green: yes, not more than the threshold", "зелене - так, не більше за поріг"));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextColored(kNo, "%s", L("orange: no, more", "помаранчеве - ні, більше"));
}

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildTree() {
    tree_counts_.clear();
    tree_question_ = 0;
    forest_leaves_.clear();
    const ic::Classifier* model = active_.Model().get();
    if (const auto* tree = dynamic_cast<const ic::DecisionTreeClassifier*>(model)) {
        path_ = ic::TreePath(*tree, features_);
        // The training images sent down the tree, to count how many reached each node of
        // the path: what the tree saw when it chose each question.
        BuildTrainingRows();
        const auto& nodes = tree->Nodes();
        const std::size_t classes = prediction_.scores.size();
        const std::size_t columns = features_.size();
        tree_counts_.assign(nodes.size(), std::vector<int>(classes, 0));
        for (std::size_t r = 0; r < train_labels_.size(); ++r) {
            const int label = train_labels_[r];
            if (label < 0 || static_cast<std::size_t>(label) >= classes) {
                continue;
            }
            const float* row = train_features_.data() + r * columns;
            int index = 0;
            while (index >= 0 && static_cast<std::size_t>(index) < nodes.size()) {
                ++tree_counts_[static_cast<std::size_t>(index)][static_cast<std::size_t>(label)];
                const auto& node = nodes[static_cast<std::size_t>(index)];
                if (node.feature < 0) {
                    break;
                }
                index = row[node.feature] <= node.threshold ? node.left : node.right;
            }
        }
    } else if (const auto* forest = dynamic_cast<const ic::RandomForestClassifier*>(model)) {
        votes_ = ic::ForestVotes(*forest, features_);
        for (const ic::DecisionTreeClassifier& member : forest->Trees()) {
            const std::vector<ic::TreeStep> path = ic::TreePath(member, features_);
            forest_leaves_.push_back(path.empty() ? std::vector<float>{}
                                                  : member.Nodes()[static_cast<std::size_t>(path.back().node)].distribution);
        }
        forest_tree_ = std::clamp(forest_tree_, 0, std::max(0, static_cast<int>(votes_.size()) - 1));
        if (!forest->Trees().empty()) {
            forest_path_ = ic::TreePath(forest->Trees()[static_cast<std::size_t>(forest_tree_)], features_);
        }
    }
}

// --- Shared pieces -------------------------------------------------------------------------

void ExplainPanel::DrawPathTable(const char* id, const std::vector<ic::TreeStep>& path, int* clicked) {
    if (!ImGui::BeginTable(id, 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    ImGui::TableSetupColumn("№");
    ImGui::TableSetupColumn(L("where it looks", "куди дивиться"));
    ImGui::TableSetupColumn(L("question", "запитання"));
    ImGui::TableSetupColumn(L("here", "тут"));
    ImGui::TableSetupColumn(L("answer", "відповідь"));
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < path.size(); ++i) {
        const ic::TreeStep& step = path[i];
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushID(static_cast<int>(i));
        if (step.feature < 0) {
            ImGui::TextColored(kGood, "%s", L("leaf", "листок"));
            ImGui::TableSetColumnIndex(1);
            ImGui::TextDisabled("%s", L("the answer is here", "тут відповідь"));
            ImGui::PopID();
            break;
        }
        if (ImGui::Selectable(Format("%zu", i + 1).c_str(), clicked != nullptr && *clicked == static_cast<int>(i),
                              ImGuiSelectableFlags_SpanAllColumns) &&
            clicked != nullptr) {
            *clicked = static_cast<int>(i);
        }
        ImGui::PopID();
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), static_cast<std::size_t>(step.feature), spec_).c_str());
        ImGui::TableSetColumnIndex(2);
        ImGui::Text(L("not more than %.3f?", "не більше за %.3f?"), step.threshold);
        ImGui::TableSetColumnIndex(3);
        ImGui::Text("%.3f", step.value);
        ImGui::TableSetColumnIndex(4);
        ImGui::TextColored(step.went_left ? kYes : kNo, "%s", step.went_left ? L("yes, left", "так, ліворуч") : L("no, right", "ні, праворуч"));
    }
    ImGui::EndTable();
}

void ExplainPanel::DrawQuestion(const ic::DecisionTreeClassifier& tree, const std::vector<ic::TreeStep>& path, std::size_t step,
                                bool counted) {
    if (step >= path.size() || path[step].feature < 0) {
        return;
    }
    const ic::TreeStep& question = path[step];
    const auto feature = static_cast<std::size_t>(question.feature);
    const std::string where = LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), feature, spec_);

    Section(Format(L("Question %zu of %zu", "Запитання %zu з %zu"), step + 1, path.size() - 1).c_str());
    Big(Format(L("Is \"%s\" not more than %.3f?", "Чи «%s» не більше за %.3f?"), where.c_str(), question.threshold).c_str(), kAccent);
    if (kind_ == ic::FeatureKind::kRawPixels && question.threshold < 0.05f) {
        ImGui::TextDisabled("%s", L("In other words: is this pixel empty, with no stroke on it?",
                                    "Іншими словами: чи цей піксель порожній, без риски?"));
    } else if (kind_ == ic::FeatureKind::kRawPixels && question.threshold > 0.95f) {
        ImGui::TextDisabled("%s", L("In other words: is this pixel anything less than fully bright?",
                                    "Іншими словами: чи цей піксель хоч трохи не повністю яскравий?"));
    }
    std::vector<std::size_t> asked;
    for (std::size_t i = 0; i <= step; ++i) {
        asked.push_back(static_cast<std::size_t>(path[i].feature));
    }
    const bool placed = kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog;
    if (placed) {
        DrawFeatureMap("question_map", asked, 170.0f, static_cast<int>(step));
        ImGui::SameLine(0.0f, 24.0f);
    }
    ImGui::BeginGroup();
    float low = std::min(question.value, question.threshold);
    float high = std::max(question.value, question.threshold);
    const std::size_t columns = features_.size();
    for (std::size_t r = 0; r < train_labels_.size(); ++r) {
        low = std::min(low, train_features_[r * columns + feature]);
        high = std::max(high, train_features_[r * columns + feature]);
    }
    if (kind_ == ic::FeatureKind::kRawPixels) {
        low = 0.0f;
        high = 1.0f;
    }
    ThresholdLine(low, high, question.threshold, question.value, std::min(420.0f, ImGui::GetContentRegionAvail().x - 8.0f));
    ImGui::Spacing();
    const std::string comparison = question.went_left ? Format(L("%.3f is not more than %.3f", "%.3f не більше за %.3f"), question.value, question.threshold)
                                                      : Format(L("%.3f is more than %.3f", "%.3f більше за %.3f"), question.value, question.threshold);
    ImGui::TextUnformatted(comparison.c_str());
    Big(question.went_left ? L("Yes: go left", "Так: ідемо ліворуч") : L("No: go right", "Ні: ідемо праворуч"),
        question.went_left ? kYes : kNo);
    ImGui::EndGroup();

    // Why this question: the groups before and after it.
    Section(L("Why this question", "Чому саме це запитання"));
    Plain(kWhyText);
    const auto& nodes = tree.Nodes();
    const auto& node = nodes[static_cast<std::size_t>(question.node)];
    if (node.left < 0 || node.right < 0) {
        return;
    }
    const auto& left = nodes[static_cast<std::size_t>(node.left)];
    const auto& right = nodes[static_cast<std::size_t>(node.right)];
    const ic::SplitCriterion criterion = tree.Params().criterion;
    const auto count = [&](int index) {
        if (!counted || static_cast<std::size_t>(index) >= tree_counts_.size()) {
            return -1;
        }
        const std::vector<int>& counts = tree_counts_[static_cast<std::size_t>(index)];
        return std::accumulate(counts.begin(), counts.end(), 0);
    };
    const int n = count(question.node);
    const int n_left = count(node.left);
    const int n_right = count(node.right);
    const float strip = std::min(420.0f, ImGui::GetContentRegionAvail().x - 200.0f);
    const auto group_row = [&](const char* id, const char* name, const std::vector<float>& shares, int images, const ImVec4& colour) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(colour, "%s", name);
        ImGui::TableSetColumnIndex(1);
        if (images >= 0) {
            ImGui::Text("%d", images);
        } else {
            ImGui::TextDisabled("-");
        }
        ImGui::TableSetColumnIndex(2);
        ClassStrip(id, shares, active_.ClassNames(), strip, 18.0f);
        ImGui::TableSetColumnIndex(3);
        ImGui::Text("%.3f", Impurity(shares, criterion));
    };
    if (ImGui::BeginTable("question_groups", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("group", "група"));
        ImGui::TableSetupColumn(L("images", "зображень"));
        ImGui::TableSetupColumn(L("classes in it (hover for shares)", "класи в ній (наведіть - частки)"));
        ImGui::TableSetupColumn(L("impurity", "нечистота"));
        ImGui::TableHeadersRow();
        group_row("before", L("before the question", "до запитання"), node.distribution, n, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        group_row("yes", L("\"yes\" branch", "гілка «так»"), left.distribution, n_left, kYes);
        group_row("no", L("\"no\" branch", "гілка «ні»"), right.distribution, n_right, kNo);
        ImGui::EndTable();
    }

    if (criterion == ic::SplitCriterion::kEntropy) {
        Formula(L("impurity = −( p1·log2 p1 + p2·log2 p2 + ... + pK·log2 pK )",
                  "нечистота = −( p1·log2 p1 + p2·log2 p2 + ... + pK·log2 pK )"));
    } else {
        Formula(L("impurity = 1 − ( p1² + p2² + ... + pK² )", "нечистота = 1 − ( p1² + p2² + ... + pK² )"));
    }
    Symbols("impurity_symbols",
            {{"p1 ... pK", L("the share of each class in the group (0.25 means a quarter of its images)",
                             "частка кожного класу в групі (0.25 - це чверть її зображень)"), ""},
             {"K", L("how many classes there are", "скільки є класів"), Format("%zu", prediction_.scores.size())}});
    ImGui::Text(L("before:  %s", "до:  %s"), ImpurityWorked(node.distribution, criterion).c_str());
    ImGui::TextColored(kYes, L("\"yes\": %s", "«так»: %s"), ImpurityWorked(left.distribution, criterion).c_str());
    ImGui::TextColored(kNo, L("\"no\":  %s", "«ні»:  %s"), ImpurityWorked(right.distribution, criterion).c_str());
    if (n > 0 && n_left >= 0 && n_right >= 0) {
        const float before = Impurity(node.distribution, criterion);
        const float after = (static_cast<float>(n_left) * Impurity(left.distribution, criterion) +
                             static_cast<float>(n_right) * Impurity(right.distribution, criterion)) /
                            static_cast<float>(n);
        ImGui::Spacing();
        Formula(L("after = ( n_yes · impurity_yes + n_no · impurity_no ) / n",
                  "після = ( n_так · нечистота_так + n_ні · нечистота_ні ) / n"));
        Symbols("after_symbols",
                {{"n", L("training images before the question", "навчальних зображень до запитання"), Format("%d", n)},
                 {L("n_yes, n_no", "n_так, n_ні"), L("how many of them went to each branch", "скільки з них пішло в кожну гілку"),
                  Format("%d, %d", n_left, n_right)}});
        ImGui::Text(L("after = ( %d · %.3f + %d · %.3f ) / %d = %.3f", "після = ( %d · %.3f + %d · %.3f ) / %d = %.3f"), n_left,
                    Impurity(left.distribution, criterion), n_right, Impurity(right.distribution, criterion), n, after);
        Big(Format(L("impurity %.3f -> %.3f: the question removed %.3f", "нечистота %.3f -> %.3f: запитання прибрало %.3f"), before,
                   after, before - after)
                .c_str(),
            kGood);
        Note({"Of all the numbers and thresholds it tried here, this question lowered the impurity the most.",
              "З усіх чисел і порогів, які дерево тут перепробувало, саме це запитання знизило нечистоту найбільше."});
        // The shares counted here from the training images against those the tree keeps.
        bool agrees = true;
        for (int index : {question.node, node.left, node.right}) {
            const std::vector<int>& counts = tree_counts_[static_cast<std::size_t>(index)];
            const int total = std::accumulate(counts.begin(), counts.end(), 0);
            for (std::size_t c = 0; c < counts.size() && total > 0; ++c) {
                agrees = agrees && std::abs(static_cast<float>(counts[c]) / static_cast<float>(total) -
                                            nodes[static_cast<std::size_t>(index)].distribution[c]) < 1e-3f;
            }
        }
        if (train_rows_trained_ && !train_rows_sampled_) {
            Verdict(agrees, agrees ? L("The training images, sent down the tree here, give exactly the shares the tree keeps.",
                                       "Навчальні зображення, пропущені тут крізь дерево, дають точно ті частки, що зберігає дерево.")
                                   : L("The training images sent down the tree here give slightly different shares (augmented "
                                       "copies are not counted here).",
                                       "Навчальні зображення, пропущені тут крізь дерево, дають трохи інші частки (змінені копії "
                                       "тут не враховано)."));
        } else {
            Note({"The counts are from the loaded images, not exactly the ones the tree learned from.",
                  "Кількості пораховано на завантажених зображеннях, а не точно на тих, на яких училось дерево."});
        }
    } else {
        Note({"Each tree of a forest learned from its own random selection of images, so only the shares are shown here.",
              "Кожне дерево лісу вчилось на своїй випадковій вибірці зображень, тож тут показано лише частки."});
    }
}

void ExplainPanel::DrawLeaf(const ic::DecisionTreeClassifier& tree, const std::vector<ic::TreeStep>& path) {
    if (path.empty()) {
        return;
    }
    const auto& leaf = tree.Nodes()[static_cast<std::size_t>(path.back().node)];
    const std::vector<float>& shares = leaf.distribution;
    ClassStrip("leaf_strip", shares, active_.ClassNames(), std::min(520.0f, ImGui::GetContentRegionAvail().x - 8.0f), 26.0f);
    ImGui::Spacing();
    std::vector<std::size_t> order(shares.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return shares[a] > shares[b]; });
    const int leaf_images = static_cast<std::size_t>(path.back().node) < tree_counts_.size()
                                ? std::accumulate(tree_counts_[static_cast<std::size_t>(path.back().node)].begin(),
                                                  tree_counts_[static_cast<std::size_t>(path.back().node)].end(), 0)
                                : -1;
    if (ImGui::BeginTable("leaf_shares", leaf_images > 0 ? 3 : 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        if (leaf_images > 0) {
            ImGui::TableSetupColumn(L("training images here", "навчальних зображень тут"));
        }
        ImGui::TableSetupColumn(L("share", "частка"));
        ImGui::TableHeadersRow();
        for (std::size_t c : order) {
            if (shares[c] <= 0.0f) {
                break;
            }
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(ClassColour(static_cast<int>(c))), "%s%s", ClassName(static_cast<int>(c)),
                               static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
            int column = 1;
            if (leaf_images > 0) {
                ImGui::TableSetColumnIndex(column++);
                ImGui::Text("%d", tree_counts_[static_cast<std::size_t>(path.back().node)][c]);
            }
            ImGui::TableSetColumnIndex(column);
            ImGui::Text("%.1f%%", shares[c] * 100.0f);
        }
        ImGui::EndTable();
    }
    const std::size_t best = order.front();
    Big(Format(L("Answer: %s, share %.0f%%", "Відповідь: %s, частка %.0f%%"), ClassName(static_cast<int>(best)), shares[best] * 100.0f).c_str(),
        kGood);
}

// --- Decision tree ---------------------------------------------------------------------------

void ExplainPanel::PageTreePath(const ic::DecisionTreeClassifier& tree) {
    Plain(kTreePathText);
    if (path_.empty()) {
        return;
    }
    Section(L("The path of this image", "Шлях цього зображення"));
    std::vector<std::size_t> asked;
    for (const ic::TreeStep& step : path_) {
        if (step.feature >= 0) {
            asked.push_back(static_cast<std::size_t>(step.feature));
        }
    }
    if (kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog) {
        ImGui::BeginGroup();
        DrawFeatureMap("path_map", asked, 200.0f, -1);
        ImGui::TextDisabled("%s", L("numbers: the order of the questions", "числа - порядок запитань"));
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 20.0f);
    }
    ImGui::BeginGroup();
    int clicked = -1;
    DrawPathTable("tree_path", path_, &clicked);
    if (clicked >= 0) {
        page_ = tree_first_page_ + clicked;
    }
    ImGui::EndGroup();

    Section(L("The tree as a whole", "Дерево загалом"));
    std::size_t leaves = 0;
    for (const auto& node : tree.Nodes()) {
        leaves += node.feature < 0 ? 1 : 0;
    }
    Symbols("tree_facts",
            {{L("questions", "запитань"), L("places where the tree branches", "місць, де дерево розгалужується"),
              Format("%zu", tree.Nodes().size() - leaves)},
             {L("leaves", "листків"), L("places where an answer is written", "місць, де записано відповідь"), Format("%zu", leaves)},
             {L("depth", "глибина"), L("the most questions on any path", "найбільше запитань на будь-якому шляху"), Format("%d", tree.Depth())},
             {L("this path", "цей шлях"), L("questions this image was asked", "запитань поставлено цьому зображенню"),
              Format("%zu", path_.size() - 1)}});
}

void ExplainPanel::PageTreeQuestion(std::size_t step, const ic::DecisionTreeClassifier& tree) {
    Plain(kQuestionText);
    DrawQuestion(tree, path_, step, true);
}

void ExplainPanel::PageTreeLeaf(const ic::DecisionTreeClassifier& tree) {
    Plain(kLeafText);
    Section(Format(L("The leaf, after %zu questions", "Листок, після %zu запитань"), path_.empty() ? 0 : path_.size() - 1).c_str());
    DrawLeaf(tree, path_);
    Section(L("The formula", "Формула"));
    Formula(L("share = n_class / n_leaf", "частка = n_класу / n_листка"));
    const auto leaf_node = path_.empty() ? std::size_t{0} : static_cast<std::size_t>(path_.back().node);
    if (leaf_node < tree_counts_.size()) {
        const std::vector<int>& counts = tree_counts_[leaf_node];
        const int total = std::accumulate(counts.begin(), counts.end(), 0);
        const auto best = static_cast<std::size_t>(std::max_element(counts.begin(), counts.end()) - counts.begin());
        Symbols("leaf_symbols",
                {{L("n_class", "n_класу"), L("training images of the class that ended up in this leaf",
                                             "навчальних зображень класу, що потрапили в цей листок"),
                  Format(L("%d for %s", "%d для %s"), counts[best], ClassName(static_cast<int>(best)))},
                 {L("n_leaf", "n_листка"), L("all training images in this leaf", "усіх навчальних зображень у цьому листку"), Format("%d", total)}});
        if (total > 0) {
            ImGui::Text("%s: %d / %d = %.1f%%", ClassName(static_cast<int>(best)), counts[best], total,
                        100.0f * static_cast<float>(counts[best]) / static_cast<float>(total));
        }
        if (total > 0 && counts[best] < total && static_cast<int>(path_.size()) - 1 >= tree.Params().max_depth) {
            Note({"The leaf is mixed: the tree stopped here because it reached its largest allowed depth (the Max depth "
                  "parameter), not because the images were sorted out.",
                  "Листок перемішаний: дерево зупинилось тут, бо досягло найбільшої дозволеної глибини (параметр Max "
                  "depth), а не тому, що зображення розсортовано."});
        }
    }
    const bool agrees = !path_.empty() && tree.Nodes()[static_cast<std::size_t>(path_.back().node)].distribution == prediction_.scores;
    Verdict(agrees, agrees ? L("These shares are exactly what the model returned.", "Ці частки - точно те, що повернула модель.")
                           : L("These shares differ from what the model returned.", "Ці частки відрізняються від того, що повернула модель."));
}

// --- Random forest ---------------------------------------------------------------------------

void ExplainPanel::PageForestVotes() {
    Plain(kForestVotesText);
    const auto* forest = dynamic_cast<const ic::RandomForestClassifier*>(active_.Model().get());
    if (votes_.empty() || forest == nullptr) {
        return;
    }
    Section(Format(L("%zu trees, one square each", "%zu дерев, по квадрату на кожне"), votes_.size()).c_str());
    const float square = 30.0f;
    const float width = ImGui::GetContentRegionAvail().x;
    const int per_row = std::max(1, static_cast<int>(width / (square + 4.0f)));
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    for (std::size_t t = 0; t < votes_.size(); ++t) {
        const int column = static_cast<int>(t) % per_row;
        const int row = static_cast<int>(t) / per_row;
        const ImVec2 from(origin.x + static_cast<float>(column) * (square + 4.0f), origin.y + static_cast<float>(row) * (square + 4.0f));
        ImGui::SetCursorScreenPos(from);
        ImGui::PushID(static_cast<int>(t));
        if (ImGui::InvisibleButton("tree", ImVec2(square, square))) {
            forest_tree_ = static_cast<int>(t);
            forest_path_ = ic::TreePath(forest->Trees()[t], features_);
            tree_question_ = 0;
            page_ += 1;  // straight to that tree
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(L("tree %zu answers %s; click to follow it", "дерево %zu відповідає %s; клацніть, щоб пройти його"), t + 1,
                              ClassName(votes_[t]));
        }
        ImGui::PopID();
        draw->AddRectFilled(from, ImVec2(from.x + square, from.y + square), ClassColour(votes_[t]), 3.0f);
        const char* name = ClassName(votes_[t]);
        const ImVec2 size = ImGui::CalcTextSize(name);
        draw->AddText(ImVec2(from.x + (square - size.x) * 0.5f, from.y + (square - size.y) * 0.5f), IM_COL32(20, 20, 30, 255), name);
    }
    const int rows = (static_cast<int>(votes_.size()) + per_row - 1) / per_row;
    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + static_cast<float>(rows) * (square + 4.0f) + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));

    Section(L("How many trees said what", "Скільки дерев що сказали"));
    std::vector<float> counts(prediction_.scores.size(), 0.0f);
    for (int vote : votes_) {
        if (vote >= 0 && static_cast<std::size_t>(vote) < counts.size()) {
            counts[static_cast<std::size_t>(vote)] += 1.0f;
        }
    }
    ClassStrip("votes_strip", counts, active_.ClassNames(), std::min(520.0f, ImGui::GetContentRegionAvail().x - 8.0f), 26.0f);
    std::vector<std::size_t> order(counts.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return counts[a] > counts[b]; });
    for (std::size_t c : order) {
        if (counts[c] <= 0.0f) {
            break;
        }
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(ClassColour(static_cast<int>(c))), L("%s: %.0f of %zu trees", "%s: %.0f із %zu дерев"),
                           ClassName(static_cast<int>(c)), counts[c], votes_.size());
    }
}

void ExplainPanel::PageForestTree() {
    Plain(kForestTreeText);
    const auto* forest = dynamic_cast<const ic::RandomForestClassifier*>(active_.Model().get());
    if (votes_.empty() || forest == nullptr) {
        return;
    }
    int tree_number = forest_tree_ + 1;
    ImGui::SetNextItemWidth(220.0f);
    if (ImGui::SliderInt(L("Tree", "Дерево"), &tree_number, 1, static_cast<int>(votes_.size()))) {
        forest_tree_ = tree_number - 1;
        forest_path_ = ic::TreePath(forest->Trees()[static_cast<std::size_t>(forest_tree_)], features_);
        tree_question_ = 0;
    }
    ImGui::SameLine();
    ImGui::Text(L("answers %s", "відповідає %s"), ClassName(votes_[static_cast<std::size_t>(forest_tree_)]));
    const ic::DecisionTreeClassifier& tree = forest->Trees()[static_cast<std::size_t>(forest_tree_)];

    Section(L("Its path", "Його шлях"));
    std::vector<std::size_t> asked;
    for (const ic::TreeStep& step : forest_path_) {
        if (step.feature >= 0) {
            asked.push_back(static_cast<std::size_t>(step.feature));
        }
    }
    if (kind_ == ic::FeatureKind::kRawPixels || kind_ == ic::FeatureKind::kHog) {
        DrawFeatureMap("forest_map", asked, 170.0f, -1);
        ImGui::SameLine(0.0f, 20.0f);
    }
    ImGui::BeginGroup();
    DrawPathTable("forest_path", forest_path_, &tree_question_);
    ImGui::EndGroup();
    if (tree_question_ >= 0 && static_cast<std::size_t>(tree_question_) + 1 < forest_path_.size()) {
        DrawQuestion(tree, forest_path_, static_cast<std::size_t>(tree_question_), false);
    }
    Section(L("Its leaf", "Його листок"));
    DrawLeaf(tree, forest_path_);
}

void ExplainPanel::PageForestAverage() {
    Plain(kForestAverageText);
    if (forest_leaves_.empty()) {
        return;
    }
    const std::size_t classes = prediction_.scores.size();
    const std::size_t trees = forest_leaves_.size();
    std::vector<float> average(classes, 0.0f);
    std::vector<int> votes(classes, 0);
    for (std::size_t t = 0; t < trees; ++t) {
        for (std::size_t c = 0; c < classes && c < forest_leaves_[t].size(); ++c) {
            average[c] += forest_leaves_[t][c] / static_cast<float>(trees);
        }
        if (t < votes_.size() && votes_[t] >= 0 && static_cast<std::size_t>(votes_[t]) < classes) {
            ++votes[static_cast<std::size_t>(votes_[t])];
        }
    }
    Section(L("The formula", "Формула"));
    Formula("p = ( p1 + p2 + ... + pT ) / T");
    Symbols("forest_symbols",
            {{"T", L("how many trees", "скільки дерев"), Format("%zu", trees)},
             {"p1 ... pT", L("the share of the class in the leaf each tree reached", "частка класу в листку, до якого дійшло кожне дерево"), ""},
             {"p", L("the forest's share for the class", "частка лісу для класу"), ""}});

    std::vector<std::size_t> order(classes);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return average[a] > average[b]; });
    {
        // The winner's average written out, tree by tree.
        const std::size_t best = order.front();
        std::string sum;
        double total = 0.0;
        for (std::size_t t = 0; t < trees; ++t) {
            const float share = best < forest_leaves_[t].size() ? forest_leaves_[t][best] : 0.0f;
            total += share;
            if (t < 6) {
                sum += (t > 0 ? " + " : "") + Format("%.2f", share);
            } else if (t == 6) {
                sum += " + ...";
            }
        }
        ImGui::TextUnformatted(Format(L("For %s:  p = ( %s ) / %zu = %.2f / %zu = %.3f", "Для %s:  p = ( %s ) / %zu = %.2f / %zu = %.3f"),
                                      ClassName(static_cast<int>(best)), sum.c_str(), trees, total, trees, total / static_cast<double>(trees))
                                   .c_str());
    }

    Section(L("Every class", "Кожен клас"));
    bool agrees = true;
    if (ImGui::BeginTable("forest_average", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("class", "клас"));
        ImGui::TableSetupColumn(L("trees that voted for it", "дерев голосували за нього"));
        ImGui::TableSetupColumn(L("average share p", "середня частка p"));
        ImGui::TableSetupColumn(L("the model's p", "p моделі"));
        ImGui::TableHeadersRow();
        for (std::size_t c : order) {
            if (average[c] <= 0.0f && votes[c] == 0) {
                continue;
            }
            agrees = agrees && std::abs(average[c] - prediction_.scores[c]) < 1e-4f;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(static_cast<int>(c) == prediction_.label ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s%s",
                               ClassName(static_cast<int>(c)), static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%d", votes[c]);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%.1f%%", average[c] * 100.0f);
            ImGui::TableSetColumnIndex(3);
            ImGui::TextColored(kAccent, "%.1f%%", prediction_.scores[c] * 100.0f);
        }
        ImGui::EndTable();
    }
    Verdict(agrees, agrees ? L("The averages counted here match what the model returned.", "Пораховані тут середні збігаються з тим, що повернула модель.")
                           : L("The averages counted here differ from the model's.", "Пораховані тут середні відрізняються від модельних."));
    Big(Format(L("Answer: %s, average share %.0f%%", "Відповідь: %s, середня частка %.0f%%"), ClassName(static_cast<int>(order.front())),
               average[order.front()] * 100.0f)
            .c_str(),
        kGood);
    const auto most_voted = static_cast<std::size_t>(std::max_element(votes.begin(), votes.end()) - votes.begin());
    if (most_voted != order.front()) {
        Note({"Here the most votes and the largest average disagree: the trees for the winner were surer.",
              "Тут найбільше голосів і найбільше середнє не збігаються: дерева за переможця були впевненішими."});
    }
}

}  // namespace gui
