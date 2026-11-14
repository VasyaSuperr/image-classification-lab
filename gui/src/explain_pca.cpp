#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/pca.h"
#include "ic/preprocess.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

const ImU32 kSelected = IM_COL32(255, 210, 60, 255);

// What the PCA extractor itself starts from: every pixel value divided by 255.
std::vector<float> RawOf(const ic::Image& image, std::size_t inputs) {
    std::vector<float> raw(inputs, 0.0f);
    for (std::size_t i = 0; i < inputs && i < image.pixels.size(); ++i) {
        raw[i] = static_cast<float>(image.pixels[i]) / 255.0f;
    }
    return raw;
}

// The plus and minus between pictures of a sum, centred on the picture height.
void Operator(const char* text, float side) {
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(0.0f, side * 0.38f));
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.4f);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
    ImGui::EndGroup();
    ImGui::SameLine();
}

void HeatmapLegend() {
    ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.40f, 1.0f), "%s", L("red: plus", "червоне - плюс"));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextColored(ImVec4(0.45f, 0.60f, 1.0f, 1.0f), "%s", L("blue: minus", "синє - мінус"));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextDisabled("%s", L("grey: zero", "сіре - нуль"));
}

const ic::Text kLearnedText = {
    "PCA first learns from the training images (up to 2000 of the training part, never the "
    "test ones). It finds two things. The average image: pixel by pixel, the mean of them all. "
    "And 32 directions: pattern pictures by which the training images differ from the average "
    "the most. The first is the biggest difference; each next one is the biggest of what is "
    "left, and repeats none of the earlier ones. Click a direction to follow it on the next step.",
    "PCA спершу вчиться на навчальних зображеннях (до 2000 з навчальної частини, ніколи на "
    "тестових). Він знаходить дві речі. Середнє зображення: піксель за пікселем, середнє всіх. "
    "І 32 напрямки: картинки-шаблони, якими навчальні зображення найбільше відрізняються від "
    "середнього. Перший - найбільша відмінність; кожен наступний - найбільша з того, що "
    "лишилось, і не повторює попередніх. Клацніть напрямок, щоб простежити його на наступному кроці."};
const ic::Text kAmountText = {
    "Each of the 32 features is one number: how strongly direction k is present in this image. "
    "The average is subtracted from the image, then every pixel of the difference is multiplied "
    "by the same pixel of the direction, and all of it is added up.",
    "Кожна з 32 ознак - одне число: наскільки сильно напрямок k присутній у цьому зображенні. "
    "Від зображення віднімають середнє, потім кожен піксель різниці множать на той самий піксель "
    "напрямку, і все додають."};
const ic::Text kRebuildText = {
    "The classifier gets only these 32 numbers. How much of the image is left in them? Build it "
    "back: the average + c1 x direction 1 + c2 x direction 2 + ... Move the slider to choose how "
    "many directions to add.",
    "Класифікатор отримує лише ці 32 числа. Скільки від зображення в них лишилось? Зберемо його "
    "назад: середнє + c1 x напрямок 1 + c2 x напрямок 2 + ... Рухайте повзунок - скільки "
    "напрямків додати."};

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildPca() {
    component_textures_.clear();
    pca_steps_textures_.clear();
    pca_step_counts_.clear();
    pca_top_.clear();
    pca_top_textures_.clear();
    pca_shares_.clear();
    pca_errors_.clear();
    pca_uploaded_direction_ = -1;
    pca_uploaded_used_ = -1;
    const auto* pca = dynamic_cast<const ic::PcaExtractor*>(extractor_.get());
    if (pca == nullptr || pca->InputSize() == 0) {
        return;
    }
    const std::size_t inputs = pca->InputSize();
    const std::size_t count = pca->Components().size() / inputs;
    if (count == 0 || features_.size() != count) {
        return;
    }
    mean_texture_.Upload(ic::PcaReconstruct(*pca, {}, spec_.size, spec_.Channels()));
    for (std::size_t c = 0; c < count; ++c) {
        auto texture = std::make_unique<Texture>();
        texture->Upload(ic::PcaComponentImage(*pca, static_cast<int>(c), spec_.size, spec_.Channels()));
        component_textures_.push_back(std::move(texture));
    }
    pca_steps_textures_.clear();
    pca_step_counts_.clear();
    // The three largest amounts, each pattern turned over (red and blue swapped) when its
    // amount is negative, so that it shows what the image actually resembles.
    pca_top_.resize(count);
    std::iota(pca_top_.begin(), pca_top_.end(), std::size_t{0});
    std::sort(pca_top_.begin(), pca_top_.end(), [&](std::size_t a, std::size_t b) { return std::abs(features_[a]) > std::abs(features_[b]); });
    pca_top_.resize(std::min<std::size_t>(3, count));
    pca_top_textures_.clear();
    for (std::size_t c : pca_top_) {
        ic::Image pattern = ic::PcaComponentImage(*pca, static_cast<int>(c), spec_.size, spec_.Channels());
        if (features_[c] < 0.0f && pattern.channels == 3) {
            for (std::size_t p = 0; p + 2 < pattern.pixels.size(); p += 3) {
                std::swap(pattern.pixels[p], pattern.pixels[p + 2]);
            }
        }
        auto texture = std::make_unique<Texture>();
        texture->Upload(pattern);
        pca_top_textures_.push_back(std::move(texture));
    }
    for (int used : {0, 1, 4, 8, 16, 32}) {
        if (used > static_cast<int>(count)) {
            break;
        }
        std::vector<float> amounts(count, 0.0f);
        std::copy_n(features_.begin(), used, amounts.begin());
        auto texture = std::make_unique<Texture>();
        texture->Upload(ic::PcaReconstruct(*pca, amounts, spec_.size, spec_.Channels()));
        pca_steps_textures_.push_back(std::move(texture));
        pca_step_counts_.push_back(used);
    }
    pca_direction_ = std::clamp(pca_direction_, 0, static_cast<int>(count) - 1);
    pca_used_ = static_cast<int>(count);

    const std::vector<float>& mean = pca->Mean();
    const float* directions = pca->Components().data();
    std::vector<float> difference = RawOf(prepared_, inputs);
    const std::vector<float> raw = difference;
    for (std::size_t i = 0; i < inputs; ++i) {
        difference[i] -= mean[i];
    }
    pca_difference_texture_.Upload(ic::WeightsToHeatmap(difference, spec_.size, spec_.Channels()));

    // How far the image built back from the first n directions is from the image, as the
    // mean brightness difference per pixel, the way the picture shows it (clamped to 0..1).
    std::vector<float> rebuilt = mean;
    const auto error = [&] {
        double sum = 0.0;
        for (std::size_t i = 0; i < inputs; ++i) {
            sum += std::abs(std::clamp(rebuilt[i], 0.0f, 1.0f) - raw[i]);
        }
        return static_cast<float>(sum / static_cast<double>(inputs) * 255.0);
    };
    pca_errors_.push_back(error());
    for (std::size_t c = 0; c < count; ++c) {
        for (std::size_t i = 0; i < inputs; ++i) {
            rebuilt[i] += features_[c] * directions[c * inputs + i];
        }
        pca_errors_.push_back(error());
    }

    // The share of the training images' spread each direction carries: the mean square of
    // its amount over the mean square distance from the average. Measured on the rows the
    // model trained on when they are known, on the dataset otherwise.
    std::vector<std::size_t> rows;
    if (ModelIsFromLastRun()) {
        rows = training_.LastResult().model_train_rows;
    } else {
        rows.resize(dataset_.GetDataset().samples.size());
        std::iota(rows.begin(), rows.end(), std::size_t{0});
    }
    const std::size_t step = std::max<std::size_t>(1, rows.size() / 1000);
    std::vector<double> along(count, 0.0);
    double total = 0.0;
    std::size_t measured = 0;
    const ic::Dataset& dataset = dataset_.GetDataset();
    for (std::size_t r = 0; r < rows.size(); r += step) {
        if (rows[r] >= dataset.samples.size()) {
            continue;
        }
        std::vector<float> x = RawOf(ic::ApplyPreprocess(dataset.samples[rows[r]].image, spec_), inputs);
        for (std::size_t i = 0; i < inputs; ++i) {
            x[i] -= mean[i];
            total += static_cast<double>(x[i]) * x[i];
        }
        for (std::size_t c = 0; c < count; ++c) {
            double amount = 0.0;
            for (std::size_t i = 0; i < inputs; ++i) {
                amount += static_cast<double>(x[i]) * directions[c * inputs + i];
            }
            along[c] += amount * amount;
        }
        ++measured;
    }
    if (total > 0.0) {
        for (double value : along) {
            pca_shares_.push_back(static_cast<float>(value / total));
        }
    }
    pca_spread_rows_ = static_cast<float>(measured);
}

void ExplainPanel::PcaNotFitted() {
    Lead({"PCA has to learn its average and directions from training images first. Train a model on PCA "
          "(Features: PCA, then Run) or load one, to see this step.",
          "PCA спершу має вивчити своє середнє й напрямки на навчальних зображеннях. Навчіть модель на PCA "
          "(Features: PCA, потім Run) або завантажте її, щоб побачити цей крок."});
}

// --- PCA 1: the average and the directions --------------------------------------------------

void ExplainPanel::PagePcaLearned() {
    if (component_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Lead(kLearnedText);
    Captioned("pca_mean", mean_texture_, ic::Image{}, 150.0f, L("the average image", "середнє зображення"));
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    Formula(L("average[i] = (x1[i] + x2[i] + ... + xN[i]) / N", "середнє[i] = (x1[i] + x2[i] + ... + xN[i]) / N"));
    Note({"Each direction below is a picture with a plus or a minus at every pixel:",
          "Кожен напрямок нижче - картинка, де в кожному пікселі плюс або мінус:"});
    HeatmapLegend();
    if (!pca_shares_.empty()) {
        const float together = std::accumulate(pca_shares_.begin(), pca_shares_.end(), 0.0f);
        char text[256];
        std::snprintf(text, sizeof(text), L("%.0f%% of all the ways the training images differ (measured on %.0f of them)",
                                            "%.0f%% усіх відмінностей між навчальними зображеннями (виміряно на %.0f з них)"),
                      together * 100.0f, pca_spread_rows_);
        ImGui::Spacing();
        ImGui::TextDisabled("%s", L("The 32 directions together carry:", "32 напрямки разом несуть:"));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kAccent, "%s", text);
        ImGui::PopTextWrapPos();
        Note({"Under each direction: its share. The first ones carry the most, the last ones very little.",
              "Під кожним напрямком - його частка. Перші несуть найбільше, останні - зовсім мало."});
    }
    ImGui::EndGroup();

    ImGui::Spacing();
    const float side = 66.0f;
    for (std::size_t c = 0; c < component_textures_.size(); ++c) {
        if (c > 0) {
            NextInRow(side);
        }
        ImGui::PushID(static_cast<int>(c));
        ImGui::BeginGroup();
        const ImVec4 box = Picture("direction", *component_textures_[c], ic::Image{}, side);
        if (ImGui::IsItemClicked()) {
            pca_direction_ = static_cast<int>(c);
        }
        if (static_cast<int>(c) == pca_direction_) {
            ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y - 2.0f),
                                                ImVec2(box.x + box.z + 2.0f, box.y + box.w + 2.0f), kSelected, 0.0f, 0, 2.5f);
        }
        if (c < pca_shares_.size()) {
            ImGui::TextDisabled("%zu: %.1f%%", c + 1, pca_shares_[c] * 100.0f);
        } else {
            ImGui::TextDisabled("%zu", c + 1);
        }
        ImGui::EndGroup();
        ImGui::PopID();
    }
    ImGui::Spacing();
    Note({"How they are found: a random picture is multiplied by the training data again and again (24 times), "
          "and each time it turns further towards the biggest difference. That difference is then taken out of "
          "the data and the next direction is looked for the same way.",
          "Як їх знаходять: випадкову картинку багато разів (24) множать на навчальні дані, і щоразу вона "
          "повертається ближче до найбільшої відмінності. Потім цю відмінність вилучають з даних і так само "
          "шукають наступний напрямок."});
}

// --- PCA 2: one amount worked out -----------------------------------------------------------

void ExplainPanel::PagePcaAmount() {
    const auto* pca = dynamic_cast<const ic::PcaExtractor*>(extractor_.get());
    if (pca == nullptr || component_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Lead(kAmountText);
    const std::size_t inputs = pca->InputSize();
    const int count = static_cast<int>(component_textures_.size());

    int shown = pca_direction_ + 1;
    ImGui::SetNextItemWidth(260.0f);
    if (ImGui::SliderInt(L("direction k", "напрямок k"), &shown, 1, count)) {
        pca_direction_ = std::clamp(shown - 1, 0, count - 1);
    }
    const auto k = static_cast<std::size_t>(pca_direction_);
    const std::vector<float>& mean = pca->Mean();
    const float* direction = pca->Components().data() + k * inputs;
    const std::vector<float> raw = RawOf(prepared_, inputs);
    std::vector<float> products(inputs);
    for (std::size_t i = 0; i < inputs; ++i) {
        products[i] = (raw[i] - mean[i]) * direction[i];
    }
    if (pca_uploaded_direction_ != pca_direction_) {
        pca_product_texture_.Upload(ic::WeightsToHeatmap(products, spec_.size, spec_.Channels()));
        pca_uploaded_direction_ = pca_direction_;
    }

    char text[320];
    std::snprintf(text, sizeof(text), L("c%zu = sum over all %zu numbers of (x[i] - average[i]) x direction%zu[i]",
                                        "c%zu = сума по всіх %zu числах: (x[i] - середнє[i]) x напрямок%zu[i]"),
                  k + 1, inputs, k + 1);
    Formula(text);

    // The sum as pictures: image - average = difference; x direction = products.
    const float side = 104.0f;
    Captioned("pca_x", prepared_texture_, prepared_, side, L("x: this image", "x: це зображення"));
    Operator("-", side);
    Captioned("pca_m", mean_texture_, ic::Image{}, side, L("the average", "середнє"));
    Operator("=", side);
    Captioned("pca_d", pca_difference_texture_, ic::Image{}, side, L("the difference", "різниця"));
    Operator("x", side);
    std::snprintf(text, sizeof(text), L("direction %zu", "напрямок %zu"), k + 1);
    Captioned("pca_k", *component_textures_[k], ic::Image{}, side, text);
    Operator("=", side);
    Captioned("pca_p", pca_product_texture_, ic::Image{}, side, L("products, pixel by pixel", "добутки, піксель за пікселем"));
    HeatmapLegend();

    // The largest terms of the sum, written out.
    std::vector<std::size_t> order(inputs);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const std::size_t listed = std::min<std::size_t>(6, inputs);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(listed), order.end(),
                      [&](std::size_t a, std::size_t b) { return std::abs(products[a]) > std::abs(products[b]); });
    ImGui::Spacing();
    if (ImGui::BeginTable("pca_terms", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("where", "звідки"));
        ImGui::TableSetupColumn("x[i]");
        ImGui::TableSetupColumn(L("average[i]", "середнє[i]"));
        ImGui::TableSetupColumn(L("difference", "різниця"));
        std::snprintf(text, sizeof(text), L("direction%zu[i]", "напрямок%zu[i]"), k + 1);
        ImGui::TableSetupColumn(text);
        ImGui::TableSetupColumn(L("product", "добуток"));
        ImGui::TableHeadersRow();
        for (std::size_t n = 0; n < listed; ++n) {
            const std::size_t i = order[n];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(LocalFeature(ic::FeatureKind::kRawPixels, i, spec_).c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%.3f", raw[i]);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%.3f", mean[i]);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%+.3f", raw[i] - mean[i]);
            ImGui::TableSetColumnIndex(4);
            ImGui::Text("%+.4f", direction[i]);
            ImGui::TableSetColumnIndex(5);
            ImGui::TextColored(products[i] >= 0.0f ? ImVec4(0.95f, 0.55f, 0.50f, 1.0f) : ImVec4(0.55f, 0.70f, 1.0f, 1.0f),
                               "%+.4f", products[i]);
        }
        ImGui::EndTable();
    }
    std::snprintf(text, sizeof(text), L("... and %zu more terms; above, the largest", "... і ще %zu доданків; вище - найбільші"),
                  inputs - listed);
    ImGui::TextDisabled("%s", text);

    float positive = 0.0f;
    float negative = 0.0f;
    for (float value : products) {
        (value >= 0.0f ? positive : negative) += value;
    }
    const float amount = positive + negative;
    std::snprintf(text, sizeof(text), L("c%zu = (all pluses %+.3f) + (all minuses %+.3f) = %+.3f",
                                        "c%zu = (усі плюси %+.3f) + (усі мінуси %+.3f) = %+.3f"),
                  k + 1, positive, negative, amount);
    Formula(text);
    if (std::abs(amount - features_[k]) < 1e-3f) {
        ImGui::TextColored(kGood, L("The same as number x%zu the classifier gets: %+.3f", "Те саме, що число x%zu, яке отримує класифікатор: %+.3f"),
                           k + 1, features_[k]);
    }
    Note({"A positive amount means the image has more of the red places of the direction than the average does, "
          "a negative one more of the blue places.",
          "Додатне число означає, що в зображенні більше червоних місць напрямку, ніж у середньому, "
          "від'ємне - більше синіх."});
}

// --- PCA 3: building the image back ---------------------------------------------------------

void ExplainPanel::PagePcaRebuild() {
    const auto* pca = dynamic_cast<const ic::PcaExtractor*>(extractor_.get());
    if (pca == nullptr || component_textures_.empty()) {
        PcaNotFitted();
        return;
    }
    Lead(kRebuildText);
    const int count = static_cast<int>(component_textures_.size());
    ImGui::SetNextItemWidth(320.0f);
    ImGui::SliderInt(L("directions added", "додано напрямків"), &pca_used_, 0, count);
    pca_used_ = std::clamp(pca_used_, 0, count);
    if (pca_uploaded_used_ != pca_used_) {
        const std::vector<float> first(features_.begin(), features_.begin() + pca_used_);
        reconstruction_texture_.Upload(ic::PcaReconstruct(*pca, first, spec_.size, spec_.Channels()));
        pca_uploaded_used_ = pca_used_;
    }

    // The sum written out with pictures, its first terms.
    const float small = 80.0f;
    Captioned("pca_mean2", mean_texture_, ic::Image{}, small, L("average", "середнє"));
    char text[256];
    for (int c = 0; c < std::min(3, pca_used_); ++c) {
        std::snprintf(text, sizeof(text), "%+.2f x", features_[static_cast<std::size_t>(c)]);
        Operator(text, small);
        std::snprintf(text, sizeof(text), L("direction %d", "напрямок %d"), c + 1);
        ImGui::PushID(c);
        Captioned("term", *component_textures_[static_cast<std::size_t>(c)], ic::Image{}, small, text);
        ImGui::PopID();
    }
    Operator(pca_used_ > 3 ? "+ ... =" : "=", small);
    std::snprintf(text, sizeof(text), L("built back from %d", "зібране з %d"), pca_used_);
    Captioned("pca_rebuilt", reconstruction_texture_, ic::Image{}, small, text);

    ImGui::Spacing();
    const float side = 170.0f;
    Captioned("pca_original", prepared_texture_, prepared_, side, L("the original", "оригінал"));
    ImGui::SameLine(0.0f, 16.0f);
    std::snprintf(text, sizeof(text), L("built back from %d of %d numbers", "зібране з %d із %d чисел"), pca_used_, count);
    Captioned("pca_rebuilt_big", reconstruction_texture_, ic::Image{}, side, text);
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    if (static_cast<std::size_t>(pca_used_) < pca_errors_.size()) {
        std::snprintf(text, sizeof(text), L("%.1f of 255 per pixel", "%.1f з 255 на піксель"),
                      pca_errors_[static_cast<std::size_t>(pca_used_)]);
        Fact(L("Differs from the original by:", "Відрізняється від оригіналу на:"), text, kWarn);
        ImGui::TextDisabled("%s", L("difference by number of directions (0 on the left):",
                                    "різниця за кількістю напрямків (0 ліворуч):"));
        ImGui::PlotLines("##pca_errors", pca_errors_.data(), static_cast<int>(pca_errors_.size()), 0, nullptr, 0.0f,
                         pca_errors_.front() * 1.05f, ImVec2(300.0f, 90.0f));
        // Where the slider is, on the curve.
        const ImVec2 padding = ImGui::GetStyle().FramePadding;
        const ImVec2 from(ImGui::GetItemRectMin().x + padding.x, ImGui::GetItemRectMin().y + padding.y);
        const ImVec2 to(ImGui::GetItemRectMax().x - padding.x, ImGui::GetItemRectMax().y - padding.y);
        const float at = from.x + (to.x - from.x) * static_cast<float>(pca_used_) /
                                      static_cast<float>(std::max<std::size_t>(1, pca_errors_.size() - 1));
        ImGui::GetWindowDrawList()->AddLine(ImVec2(at, from.y), ImVec2(at, to.y), kSelected, 2.0f);
    }
    std::snprintf(text, sizeof(text), L("%zu numbers -> %d numbers, %zu times fewer", "%zu чисел -> %d чисел, у %zu разів менше"),
                  pca->InputSize(), count, pca->InputSize() / static_cast<std::size_t>(count));
    Fact(L("Squeezed:", "Стиснуто:"), text);
    ImGui::EndGroup();

    // All amounts as bars; the ones added so far in colour.
    ImGui::Spacing();
    float largest = 1e-6f;
    for (float value : features_) {
        largest = std::max(largest, std::abs(value));
    }
    const float width = std::max(320.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 760.0f));
    const float height = 80.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("pca_amounts", ImVec2(width, height));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + height), ImGui::GetColorU32(ImGuiCol_FrameBg));
    const float middle = origin.y + height * 0.5f;
    const float bar = width / static_cast<float>(features_.size());
    for (std::size_t i = 0; i < features_.size(); ++i) {
        const float share = features_[i] / largest;
        const float x = origin.x + static_cast<float>(i) * bar;
        const bool added = static_cast<int>(i) < pca_used_;
        const ImU32 colour = share >= 0.0f ? (added ? IM_COL32(240, 110, 90, 230) : IM_COL32(240, 110, 90, 60))
                                           : (added ? IM_COL32(90, 140, 250, 230) : IM_COL32(90, 140, 250, 60));
        draw->AddRectFilled(ImVec2(x + 1.0f, std::min(middle, middle - share * height * 0.5f)),
                            ImVec2(x + bar - 1.0f, std::max(middle, middle - share * height * 0.5f)), colour);
    }
    draw->AddLine(ImVec2(origin.x, middle), ImVec2(origin.x + width, middle), IM_COL32(120, 130, 160, 160));
    if (ImGui::IsItemHovered()) {
        const auto i = std::min(features_.size() - 1,
                                static_cast<std::size_t>(std::max(0.0f, (ImGui::GetIO().MousePos.x - origin.x) / bar)));
        ImGui::SetTooltip(L("c%zu = %+.3f", "c%zu = %+.3f"), i + 1, features_[i]);
        if (ImGui::IsItemClicked()) {
            pca_used_ = static_cast<int>(i) + 1;
        }
    }
    Note({"All 32 amounts, c1 on the left: these are the features. Bright: added to the picture so far; "
          "click a bar to build up to it. What does not come back even with all 32 (fine details of the "
          "stroke) the classifier never sees.",
          "Усі 32 числа, c1 ліворуч: це і є ознаки. Яскраві - уже додані до картинки; клацніть стовпчик, "
          "щоб зібрати до нього. Те, що не повертається навіть з усіма 32 (дрібні деталі штриха), "
          "класифікатор не бачить взагалі."});
}

}  // namespace gui
