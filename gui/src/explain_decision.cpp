// The step pages of the classical classifiers, each built from that model's own fitted
// state and the image being explained.
#include "explain_panel.h"

#include "explain_widgets.h"
#include "help.h"

#include "ic/mlp.h"
#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>

namespace gui {
namespace {

using namespace widgets;

constexpr float kThumb = 84.0f;
constexpr std::size_t kStrongest = 8;

const ic::Text kCentroidsText = {
    "Nearest centroid is the simplest model here. In training it took all the images of one class and "
    "averaged them into one picture: the \"typical\" image of the class (the centroid). These averages, "
    "one per class, are the whole model.",
    "Найближчий центроїд - найпростіша модель тут. Під час навчання вона взяла всі зображення одного "
    "класу й усереднила їх в одну картинку: «типове» зображення класу (центроїд). Ці середні, по одному "
    "на клас, і є вся модель."};
const ic::Text kCentroidWorkedText = {
    "To answer, the image is compared with every class average, by the same kind of distance k-NN uses. "
    "Below, the calculation for the nearest average; the next step shows them all.",
    "Щоб відповісти, зображення порівнюють із середнім кожного класу тією самою відстанню, що й у k-NN. "
    "Нижче - розрахунок для найближчого середнього; наступний крок показує всі."};
const ic::Text kCentroidDistanceText = {
    "The class whose average is the nearest is the answer.",
    "Клас, чиє середнє найближче, - відповідь."};
}  // namespace

void ExplainPanel::BuildDecision() {
    runner_up_ = -1;
    neighbours_.clear();
    neighbour_rows_.clear();
    neighbour_augmented_.clear();
    neighbour_textures_.clear();
    centroid_textures_.clear();
    evidence_.clear();
    contributions_.clear();
    linear_scores_.clear();
    strongest_.clear();
    path_.clear();
    votes_.clear();
    forest_path_.clear();
    if (!has_prediction_ || features_.empty()) {
        return;
    }

    const ic::Classifier* model = active_.Model().get();
    const auto label = static_cast<std::size_t>(prediction_.label);
    for (std::size_t c = 0; c < prediction_.scores.size(); ++c) {
        if (c != label && (runner_up_ < 0 || prediction_.scores[c] >
                                                 prediction_.scores[static_cast<std::size_t>(runner_up_)])) {
            runner_up_ = static_cast<int>(c);
        }
    }
    const bool raw = kind_ == ic::FeatureKind::kRawPixels;
    const std::size_t columns = features_.size();

    if (const auto* knn = dynamic_cast<const ic::KnnClassifier*>(model)) {
        BuildKnn(*knn);
    } else if (const auto* centroid = dynamic_cast<const ic::NearestCentroidClassifier*>(model)) {
        const std::vector<float>& centroids = centroid->Centroids();
        const auto* pca = dynamic_cast<const ic::PcaExtractor*>(extractor_.get());
        for (std::size_t c = 0; (c + 1) * columns <= centroids.size(); ++c) {
            auto texture = std::make_unique<Texture>();
            if (raw) {
                texture->Upload(ic::RawFeaturesToImage(centroids.data() + c * columns, spec_.size, spec_.Channels()));
            } else if (pca != nullptr) {
                // A PCA centroid is a list of amounts, and PCA turns it back into the
                // average image it stands for.
                const std::vector<float> amounts(centroids.begin() + static_cast<std::ptrdiff_t>(c * columns),
                                                 centroids.begin() + static_cast<std::ptrdiff_t>((c + 1) * columns));
                texture->Upload(ic::PcaReconstruct(*pca, amounts, spec_.size, spec_.Channels()));
            }
            centroid_textures_.push_back(std::move(texture));
        }
    } else if (dynamic_cast<const ic::NaiveBayesClassifier*>(model) != nullptr) {
        BuildBayes();
    } else if (dynamic_cast<const ic::SoftmaxClassifier*>(model) != nullptr ||
               dynamic_cast<const ic::SvmClassifier*>(model) != nullptr) {
        BuildLinear();
    } else if (dynamic_cast<const ic::DecisionTreeClassifier*>(model) != nullptr ||
               dynamic_cast<const ic::RandomForestClassifier*>(model) != nullptr) {
        BuildTree();
    }
}

void ExplainPanel::DrawFeatureMap(const char* id, const std::vector<std::size_t>& features, float side,
                                  int highlight) {
    if (!kind_ || (kind_ != ic::FeatureKind::kRawPixels && kind_ != ic::FeatureKind::kHog)) {
        return;
    }
    const ImVec4 box = Picture(id, prepared_texture_, prepared_, side);
    const float pixel = box.z / static_cast<float>(std::max(1, spec_.size));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    // A place asked about more than once gets one outline with every number that looked
    // there, so the labels do not pile up.
    struct Place {
        ic::PixelBox box;
        std::string numbers;
        bool highlighted = false;
    };
    std::vector<Place> places;
    for (std::size_t i = 0; i < features.size(); ++i) {
        const std::optional<ic::PixelBox> where = ic::FeatureLocation(*kind_, features[i], spec_);
        if (!where) {
            continue;
        }
        auto same = std::find_if(places.begin(), places.end(), [&](const Place& place) {
            return place.box.x == where->x && place.box.y == where->y && place.box.width == where->width;
        });
        if (same == places.end()) {
            places.push_back({*where, std::to_string(i + 1), static_cast<int>(i) == highlight});
        } else {
            same->numbers += "," + std::to_string(i + 1);
            same->highlighted = same->highlighted || static_cast<int>(i) == highlight;
        }
    }
    for (const Place& place : places) {
        const float grow = place.box.width == 1 ? pixel * 0.6f : 0.0f;
        const ImVec2 from(box.x + place.box.x * pixel - grow, box.y + place.box.y * pixel - grow);
        const ImVec2 to(box.x + (place.box.x + place.box.width) * pixel + grow,
                        box.y + (place.box.y + place.box.height) * pixel + grow);
        const ImU32 colour = place.highlighted ? IM_COL32(80, 220, 255, 255) : IM_COL32(255, 210, 60, 200);
        draw->AddRect(from, to, colour, 0.0f, 0, place.highlighted ? 3.0f : 1.5f);
        if (highlight < 0) {
            draw->AddText(ImVec2(from.x + 2.0f, from.y + 1.0f), colour, place.numbers.c_str());
        }
    }
}

double ExplainPanel::DistanceOf(const float* other, ic::DistanceMetric metric) const {
    double sum = 0.0;
    double dot = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;
    for (std::size_t i = 0; i < features_.size(); ++i) {
        const double diff = static_cast<double>(features_[i]) - other[i];
        sum += metric == ic::DistanceMetric::kManhattan ? std::abs(diff) : diff * diff;
        dot += static_cast<double>(features_[i]) * other[i];
        norm_x += static_cast<double>(features_[i]) * features_[i];
        norm_y += static_cast<double>(other[i]) * other[i];
    }
    switch (metric) {
        case ic::DistanceMetric::kEuclidean:
            return std::sqrt(sum);
        case ic::DistanceMetric::kManhattan:
            return sum;
        case ic::DistanceMetric::kCosine:
            return norm_x > 0.0 && norm_y > 0.0 ? 1.0 - dot / (std::sqrt(norm_x) * std::sqrt(norm_y)) : 1.0;
    }
    return sum;
}

void ExplainPanel::DrawDistanceWorked(const float* other, ic::DistanceMetric metric) {
    const std::size_t count = features_.size();
    const float* x = features_.data();
    Section(L("The formula", "Формула"));
    switch (metric) {
        case ic::DistanceMetric::kEuclidean:
            Formula(L("d(x, y) = √( Σ (x[i] − y[i])² )", "d(x, y) = √( Σ (x[i] − y[i])² )"));
            break;
        case ic::DistanceMetric::kManhattan:
            Formula(L("d(x, y) = Σ |x[i] − y[i]|", "d(x, y) = Σ |x[i] − y[i]|"));
            break;
        case ic::DistanceMetric::kCosine:
            Formula(L("d(x, y) = 1 − Σ x[i]·y[i] / ( √Σ x[i]² · √Σ y[i]² )",
                      "d(x, y) = 1 − Σ x[i]·y[i] / ( √Σ x[i]² · √Σ y[i]² )"));
            break;
    }
    char text[1024];
    std::vector<Symbol> legend = {
        {"x", L("this image's numbers", "числа цього зображення"), ""},
        {"y", L("the other image's numbers", "числа іншого зображення"), ""},
        {"x[i], y[i]", L("the i-th number of each: the same place in both", "i-те число кожного: те саме місце в обох"), ""},
        {"Σ", L("add up over every i", "додати по всіх i"), Format(L("%zu numbers", "%zu чисел"), count)}};
    if (metric == ic::DistanceMetric::kEuclidean) {
        legend.push_back({"√", L("the square root", "квадратний корінь"), ""});
    }
    Symbols("distance_symbols", legend);
    Section(L("The calculation: the largest terms", "Розрахунок: найбільші доданки"));

    // Every term of the sum, the largest of them listed.
    std::vector<float> terms(count);
    double dot = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float diff = x[i] - other[i];
        switch (metric) {
            case ic::DistanceMetric::kEuclidean:
                terms[i] = diff * diff;
                break;
            case ic::DistanceMetric::kManhattan:
                terms[i] = std::abs(diff);
                break;
            case ic::DistanceMetric::kCosine:
                terms[i] = x[i] * other[i];
                break;
        }
        dot += static_cast<double>(x[i]) * other[i];
        norm_x += static_cast<double>(x[i]) * x[i];
        norm_y += static_cast<double>(other[i]) * other[i];
    }
    const double sum = std::accumulate(terms.begin(), terms.end(), 0.0);
    const char* term_title = metric == ic::DistanceMetric::kEuclidean ? "(x[i] \u2212 y[i])\u00b2"
                             : metric == ic::DistanceMetric::kManhattan ? "|x[i] \u2212 y[i]|"
                                                                        : "x[i]\u00b7y[i]";

    // A colour model sees every pixel as three numbers, so the sum has three terms per
    // pixel. Listed one by one, the same pixel came up three times in three colours; here
    // a pixel's three terms are added and shown as one row.
    const bool per_pixel = kind_ == ic::FeatureKind::kRawPixels && spec_.Channels() == 3 && count % 3 == 0;
    const std::size_t group = per_pixel ? 3 : 1;
    std::vector<float> rows(count / group, 0.0f);
    for (std::size_t i = 0; i < count; ++i) {
        rows[i / group] += terms[i];
    }
    const std::size_t listed = std::min<std::size_t>(6, rows.size());
    const auto value_text = [&](const float* values, std::size_t first) {
        char buffer[64];
        if (group == 1 || (values[first] == values[first + 1] && values[first] == values[first + 2])) {
            std::snprintf(buffer, sizeof(buffer), group == 1 ? "%.3f" : "%.3f (x3)", values[first]);
        } else {
            std::snprintf(buffer, sizeof(buffer), "%.2f/%.2f/%.2f", values[first], values[first + 1], values[first + 2]);
        }
        return std::string(buffer);
    };
    if (per_pixel) {
        Note({"The model is a colour one, so each pixel gives three terms (red, green, blue); a "
              "row below adds a pixel's three together. In a black-and-white picture its three "
              "numbers are equal, marked x3.",
              "Модель кольорова, тож кожен піксель дає три доданки (червоний, зелений, синій); "
              "рядок нижче складає три доданки пікселя разом. У чорно-білої картинки три його "
              "числа однакові, позначено x3."});
    }
    if (ImGui::BeginTable("distance_terms", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                                                    ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("i");
        ImGui::TableSetupColumn(L("where", "звідки"));
        ImGui::TableSetupColumn("x[i]");
        ImGui::TableSetupColumn("y[i]");
        ImGui::TableSetupColumn(term_title);
        ImGui::TableHeadersRow();
        const auto side = static_cast<std::size_t>(spec_.size);
        for (std::size_t row : Strongest(rows, listed)) {
            const std::size_t first = row * group;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (per_pixel) {
                ImGui::Text("%zu-%zu", first + 1, first + 3);
            } else {
                ImGui::Text("%zu", first + 1);
            }
            ImGui::TableSetColumnIndex(1);
            if (per_pixel) {
                ImGui::Text(L("pixel %zu, %zu", "піксель %zu, %zu"), row % side, row / side);
            } else {
                ImGui::TextUnformatted(LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), first, spec_).c_str());
            }
            ImGui::TableSetColumnIndex(2);
            ImGui::TextUnformatted(value_text(x, first).c_str());
            ImGui::TableSetColumnIndex(3);
            ImGui::TextUnformatted(value_text(other, first).c_str());
            ImGui::TableSetColumnIndex(4);
            ImGui::TextColored(kAccent, "%.3f", rows[row]);
        }
        ImGui::EndTable();
    }
    if (per_pixel) {
        std::snprintf(text, sizeof(text), L("... and %zu more pixels, the largest shown above", "... і ще %zu пікселів; вище - найбільші"),
                      rows.size() - listed);
    } else {
        std::snprintf(text, sizeof(text), L("... and %zu more terms, the largest shown above", "... і ще %zu доданків; вище - найбільші"),
                      count - listed);
    }
    ImGui::TextDisabled("%s", text);
    Section(L("The result", "Результат"));

    switch (metric) {
        case ic::DistanceMetric::kEuclidean:
            std::snprintf(text, sizeof(text), L("sum of all %zu terms = %.3f", "сума всіх %zu доданків = %.3f"), count, sum);
            ImGui::Text("%s", text);
            std::snprintf(text, sizeof(text), "d = √%.3f = %.3f", sum, std::sqrt(sum));
            break;
        case ic::DistanceMetric::kManhattan:
            std::snprintf(text, sizeof(text), L("d = sum of all %zu terms = %.3f", "d = сума всіх %zu доданків = %.3f"), count, sum);
            break;
        case ic::DistanceMetric::kCosine: {
            const double denominator = std::sqrt(norm_x) * std::sqrt(norm_y);
            std::snprintf(text, sizeof(text), "Σ x·y = %.3f,   √Σ x² = %.3f,   √Σ y² = %.3f", dot,
                          std::sqrt(norm_x), std::sqrt(norm_y));
            ImGui::Text("%s", text);
            std::snprintf(text, sizeof(text), "d = 1 − %.3f / (%.3f · %.3f) = %.4f", dot, std::sqrt(norm_x),
                          std::sqrt(norm_y), denominator > 0.0 ? 1.0 - dot / denominator : 1.0);
            break;
        }
    }
    Big(text, kGood);
}

// --- Nearest centroid ----------------------------------------------------------------------

void ExplainPanel::PageCentroids() {
    Plain(kCentroidsText);
    Section(L("The formula", "Формула"));
    Formula(L("average[c][i] = ( x1[i] + x2[i] + ... + xN[i] ) / N",
              "середнє[c][i] = ( x1[i] + x2[i] + ... + xN[i] ) / N"));
    Symbols("centroid_symbols",
            {{"c", L("the class", "клас"), ""},
             {"x1 ... xN", L("the N training images of class c", "N навчальних зображень класу c"), ""},
             {"i", L("the place of a number: the same place in every image", "місце числа: те саме місце в кожному зображенні"), ""}});
    Section(L("The averages of every class", "Середні кожного класу"));
    bool drawn = false;
    for (std::size_t c = 0; c < centroid_textures_.size(); ++c) {
        if (!centroid_textures_[c]->Valid()) {
            continue;
        }
        if (drawn) {
            NextInRow(kThumb + 10.0f);
        }
        drawn = true;
        char caption[1024];
        std::snprintf(caption, sizeof(caption), L("average %s", "середнє %s"), ClassName(static_cast<int>(c)));
        ImGui::PushID(static_cast<int>(c));
        Captioned("centroid", *centroid_textures_[c], ic::Image{}, kThumb, caption);
        ImGui::PopID();
    }
    if (!drawn) {
        Note({"With these features the averages are lists of numbers that cannot be drawn as "
              "pictures; the next step shows the distances to them.",
              "З цими ознаками середні - це списки чисел, які не можна намалювати; наступний крок "
              "показує відстані до них."});
    }
}

void ExplainPanel::PageCentroidWorked() {
    Plain(kCentroidWorkedText);
    const auto* centroid = dynamic_cast<const ic::NearestCentroidClassifier*>(active_.Model().get());
    const std::size_t columns = features_.size();
    const auto label = static_cast<std::size_t>(prediction_.label);
    if (centroid == nullptr || (label + 1) * columns > centroid->Centroids().size()) {
        return;
    }
    Section(L("What is compared", "Що порівнюємо"));
    Captioned("centroid_this", prepared_texture_, prepared_, 110.0f, L("x: this image", "x: це зображення"));
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, 36.0f));
    Big(L("vs", "проти"), kAccent);
    ImGui::EndGroup();
    ImGui::SameLine();
    char caption[1024];
    std::snprintf(caption, sizeof(caption), L("y: average of class %s", "y: середнє класу %s"), ClassName(prediction_.label));
    if (label < centroid_textures_.size() && centroid_textures_[label]->Valid()) {
        Captioned("centroid_nearest", *centroid_textures_[label], ic::Image{}, 110.0f, caption);
    } else {
        ImGui::TextUnformatted(caption);
    }
    ImGui::Spacing();
    DrawDistanceWorked(centroid->Centroids().data() + label * columns, centroid->Params().metric);
}

void ExplainPanel::PageCentroidDistances() {
    Plain(kCentroidDistanceText);
    Section(L("The formula", "Формула"));
    Formula(L("answer = the class c with the smallest d(x, average[c])",
              "відповідь = клас c з найменшою d(x, середнє[c])"));
    Section(L("The distance to every average", "Відстань до кожного середнього"));
    // Scores are the negated distances, so that higher ranks better everywhere.
    std::vector<std::size_t> order(prediction_.scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return prediction_.scores[a] > prediction_.scores[b]; });
    float farthest = 0.0f;
    for (float score : prediction_.scores) {
        farthest = std::max(farthest, -score);
    }
    if (ImGui::BeginTable("centroid_distances", 3, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn(L("class", "клас"), ImGuiTableColumnFlags_WidthFixed, 140.0f);
        ImGui::TableSetupColumn("bar");
        ImGui::TableSetupColumn(L("distance", "відстань"), ImGuiTableColumnFlags_WidthFixed, 80.0f);
        for (std::size_t c : order) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const bool winner = static_cast<int>(c) == prediction_.label;
            ImGui::TextColored(winner ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s%s",
                               ClassName(static_cast<int>(c)), winner ? L("  <- nearest", "  <- найближче") : "");
            ImGui::TableSetColumnIndex(1);
            ImGui::ProgressBar(farthest > 0.0f ? -prediction_.scores[c] / farthest : 0.0f,
                               ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.7f), "");
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%.3f", -prediction_.scores[c]);
        }
        ImGui::EndTable();
    }
}

}  // namespace gui
