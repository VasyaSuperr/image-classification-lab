// k-NN in the simple layout: one sentence, big pictures and one number per step, the
// formula in coloured words, and the exact calculation under Details.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/pca.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

constexpr std::size_t kFar = 3;

const ImVec4 kYours(0.45f, 0.75f, 1.0f, 1.0f);   // this image
const ImVec4 kTheirs(1.0f, 0.70f, 0.35f, 1.0f);  // a stored image
const ImVec4 kResult(0.40f, 0.90f, 0.55f, 1.0f);
const ImVec4 kMuted(0.65f, 0.65f, 0.72f, 1.0f);

// Where two images differ, pixel by pixel: dark where they agree, red where they do not.
ic::Image DifferencePicture(const float* a, const float* b, int size, int channels) {
    ic::Image image;
    image.width = size;
    image.height = size;
    image.channels = 3;
    image.pixels.resize(static_cast<std::size_t>(size) * static_cast<std::size_t>(size) * 3);
    const auto plane = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    for (std::size_t p = 0; p < plane; ++p) {
        float difference = 0.0f;
        for (int c = 0; c < channels; ++c) {
            const std::size_t i = p * static_cast<std::size_t>(channels) + static_cast<std::size_t>(c);
            difference += std::abs(a[i] - b[i]);
        }
        const float t = std::clamp(difference / static_cast<float>(channels), 0.0f, 1.0f);
        image.pixels[p * 3 + 0] = static_cast<std::uint8_t>(25.0f + t * 230.0f);
        image.pixels[p * 3 + 1] = static_cast<std::uint8_t>(25.0f + t * 60.0f);
        image.pixels[p * 3 + 2] = static_cast<std::uint8_t>(35.0f + t * 40.0f);
    }
    return image;
}

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildKnn(const ic::KnnClassifier& knn) {
    knn_distances_.clear();
    knn_far_.clear();
    knn_far_textures_.clear();
    knn_rebuilt_textures_.clear();
    // Only raw pixels have a picture of where two images differ; a picture left from an
    // earlier model on raw pixels would otherwise show beside an unrelated image.
    knn_difference_texture_.Reset();
    neighbours_ = ic::KnnNeighbours(knn, features_);
    const std::size_t columns = knn.Columns();
    const std::size_t stored = knn.StoredLabels().size();
    if (neighbours_.empty() || columns != features_.size()) {
        return;
    }
    const bool raw = kind_ == ic::FeatureKind::kRawPixels;
    const ic::Dataset& dataset = dataset_.GetDataset();

    // Fit was handed the training rows first and their augmented copies after, copies per
    // row in turn, so a stored index leads back to its dataset row.
    std::vector<std::size_t> train;
    if (ModelIsFromLastRun()) {
        train = training_.LastResult().model_train_rows;
    }
    const std::size_t originals = train.size();
    const std::size_t copies = originals > 0 && stored > originals ? (stored - originals) / originals : 0;
    const auto row_of = [&](std::size_t index, bool* augmented) {
        *augmented = false;
        if (index < originals) {
            return static_cast<long long>(train[index]);
        }
        if (copies > 0) {
            *augmented = true;
            return static_cast<long long>(train[(index - originals) / copies]);
        }
        return -1LL;
    };
    // With raw pixels the stored row is the picture itself, exactly what was compared;
    // otherwise the dataset image it was computed from.
    const auto picture_of = [&](std::size_t index, long long row) {
        auto texture = std::make_unique<Texture>();
        if (raw) {
            texture->Upload(ic::RawFeaturesToImage(knn.StoredRows().data() + index * columns, spec_.size, spec_.Channels()));
        } else if (row >= 0 && static_cast<std::size_t>(row) < dataset.samples.size()) {
            texture->Upload(dataset.samples[static_cast<std::size_t>(row)].image);
        }
        return texture;
    };
    for (const ic::Neighbour& neighbour : neighbours_) {
        bool augmented = false;
        const long long row = row_of(neighbour.stored, &augmented);
        neighbour_rows_.push_back(row);
        neighbour_augmented_.push_back(augmented);
        neighbour_textures_.push_back(picture_of(neighbour.stored, row));
    }

    // Every distance, for the scale from the most alike to the least, and the least alike
    // images to show as the contrast.
    knn_distances_.resize(stored);
    for (std::size_t i = 0; i < stored; ++i) {
        knn_distances_[i] = static_cast<float>(DistanceOf(knn.StoredRows().data() + i * columns, knn.Params().metric));
    }
    std::vector<std::size_t> order(stored);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const std::size_t far = std::min(kFar, stored);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(far), order.end(),
                      [&](std::size_t a, std::size_t b) { return knn_distances_[a] > knn_distances_[b]; });
    for (std::size_t i = 0; i < far; ++i) {
        ic::Neighbour neighbour;
        neighbour.stored = order[i];
        neighbour.distance = knn_distances_[order[i]];
        neighbour.label = knn.StoredLabels()[order[i]];
        knn_far_.push_back(neighbour);
        bool augmented = false;
        knn_far_textures_.push_back(picture_of(order[i], row_of(order[i], &augmented)));
    }
    if (const auto* pca = dynamic_cast<const ic::PcaExtractor*>(extractor_.get())) {
        const auto rebuilt = [&](const float* amounts) {
            auto texture = std::make_unique<Texture>();
            texture->Upload(ic::PcaReconstruct(*pca, std::vector<float>(amounts, amounts + columns), spec_.size, spec_.Channels()));
            return texture;
        };
        knn_rebuilt_textures_.push_back(rebuilt(features_.data()));
        for (const ic::Neighbour& neighbour : neighbours_) {
            knn_rebuilt_textures_.push_back(rebuilt(knn.StoredRows().data() + neighbour.stored * columns));
        }
    }
    if (raw) {
        knn_difference_texture_.Upload(DifferencePicture(features_.data(), knn.StoredRows().data() + neighbours_.front().stored * columns,
                                                         spec_.size, spec_.Channels()));
    }
}

// --- k-NN 1: comparing ---------------------------------------------------------------------

void ExplainPanel::PageKnnDistance() {
    const auto* knn = dynamic_cast<const ic::KnnClassifier*>(active_.Model().get());
    if (neighbours_.empty() || knn == nullptr || knn_distances_.empty()) {
        return;
    }
    const std::size_t stored = knn->StoredLabels().size();
    const ic::Neighbour& nearest = neighbours_.front();
    const bool raw = kind_ == ic::FeatureKind::kRawPixels;
    if (raw) {
        Headline(Format(L("The model remembers all %zu training pictures. It compares yours with each of them and measures how "
                          "different they are.",
                          "Модель пам'ятає всі %zu навчальних картинок. Вона порівнює вашу з кожною й міряє, наскільки вони "
                          "різні."),
                        stored)
                     .c_str());
    } else {
        Headline(Format(L("The model remembers all %zu training pictures, but it compares not the pictures themselves: it "
                          "compares their fingerprints, %s.",
                          "Модель пам'ятає всі %zu навчальних картинок, але порівнює не самі картинки, а їхні відбитки - %s."),
                        stored, FingerprintName())
                     .c_str());
    }

    constexpr float kSide = 150.0f;
    Card("knn_yours", prepared_texture_, prepared_, kSide, L("yours", "ваша"), kYours);
    ImGui::SameLine(0.0f, 28.0f);
    Card("knn_nearest", *neighbour_textures_.front(), ic::Image{}, kSide,
         Format(L("the closest: %s", "найсхожіша: %s"), ClassName(nearest.label)).c_str(), kTheirs);
    if (raw && knn_difference_texture_.Valid()) {
        ImGui::SameLine(0.0f, 28.0f);
        Card("knn_difference", knn_difference_texture_, ic::Image{}, kSide, L("where they differ", "де вони різні"), kBad,
             L("red: different, dark: the same", "червоне - різне, темне - однакове"));
    }
    ImGui::Spacing();
    ImGui::Spacing();

    if (!raw) {
        // What the model actually compares: the two fingerprints and where they differ.
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
        ImGui::TextUnformatted(L("What the model sees instead:", "Що модель бачить замість картинок:"));
        ImGui::PopFont();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(FingerprintSentence());
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        const std::vector<float> theirs(knn->StoredRows().begin() + static_cast<std::ptrdiff_t>(nearest.stored * knn->Columns()),
                                        knn->StoredRows().begin() + static_cast<std::ptrdiff_t>((nearest.stored + 1) * knn->Columns()));
        const auto captioned = [&](const char* id, const char* caption, const ImVec4& colour, auto draw) {
            ImGui::BeginGroup();
            draw();
            ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.1f);
            ImGui::TextColored(colour, "%s", caption);
            ImGui::PopFont();
            ImGui::EndGroup();
            (void)id;
        };
        captioned("yours", L("your fingerprint", "ваш відбиток"), kYours, [&] {
            DrawFingerprint("fp_yours", features_, knn_rebuilt_textures_.empty() ? nullptr : knn_rebuilt_textures_[0].get(), kSide, kYours, &prepared_texture_);
        });
        ImGui::SameLine(0.0f, 28.0f);
        captioned("theirs", L("its fingerprint", "її відбиток"), kTheirs, [&] {
            DrawFingerprint("fp_theirs", theirs, knn_rebuilt_textures_.size() > 1 ? knn_rebuilt_textures_[1].get() : nullptr, kSide, kTheirs,
                            neighbour_textures_.front().get());
        });
        ImGui::SameLine(0.0f, 28.0f);
        const bool strokes = kind_ == ic::FeatureKind::kHog;
        captioned("difference", strokes ? L("where they differ", "де вони різні") : L("both together", "обидва разом"), strokes ? kBad : TextColour(),
                  [&] { DrawFingerprintDifference("fp_difference", features_, theirs, kSide, kYours, kTheirs); });
        if (!strokes) {
            ImGui::TextDisabled("%s", L("filled bars: yours, outlined: its", "заповнені стовпчики - ваш, контури - її"));
        }
        if (kind_ == ic::FeatureKind::kColorHistogram) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kWarn, "%s", L("Very different digits can have almost the same count of dark and bright dots, so for "
                                              "this method they look alike: that is why it is so often wrong.",
                                              "Зовсім різні цифри можуть мати майже однаковий підрахунок темних і світлих крапок, тож "
                                              "для цього методу вони схожі: тому він так часто помиляється."));
            ImGui::PopTextWrapPos();
        }
        ImGui::Spacing();
        ImGui::Spacing();
    }

    const auto [low, high] = std::minmax_element(knn_distances_.begin(), knn_distances_.end());
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.2f);
    ImGui::TextUnformatted(L("Difference from the closest picture:", "Відмінність від найсхожішої картинки:"));
    ImGui::PopFont();
    Big(Format("%.2f", nearest.distance).c_str(), kResult);
    // From 0, two identical pictures, to the most different picture in memory.
    (void)low;
    const std::string far_label = Format(L("%.1f: the most different", "%.1f: найвідмінніша"), *high);
    Meter("knn_meter", *high > 0.0f ? nearest.distance / *high : 0.0f, L("0: identical", "0: однакові"), far_label.c_str(), kResult,
          std::min(460.0f, ImGui::GetContentRegionAvail().x));
    ImGui::TextDisabled(L("Of all %zu pictures, this one differs least.", "З усіх %zu картинок ця відрізняється найменше."), stored);
    ImGui::Spacing();

    ImGui::TextUnformatted(L("How the difference is counted:", "Як рахують відмінність:"));
    // Every feature kind's number is a feminine noun in Ukrainian (яскравість, сила,
    // частка, кількість), so "ваша" and "її" fit them all.
    const std::string yours_number = Format(L("your %s", "ваша %s"), FingerprintNumber());
    const std::string theirs_number = Format(L("its %s", "її %s"), FingerprintNumber());
    const char* over = raw ? L(" = square root of the sum, over every dot, of ", " = корінь із суми по всіх крапках: ")
                           : L(" = square root of the sum, over every number of the fingerprint, of ",
                               " = корінь із суми по всіх числах відбитка: ");
    switch (knn->Params().metric) {
        case ic::DistanceMetric::kEuclidean:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {over, TextColour()},
                         {"(" + yours_number, kYours},
                         {" − ", TextColour()},
                         {theirs_number + ")²", kTheirs}});
            break;
        case ic::DistanceMetric::kManhattan:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {raw ? L(" = the sum, over every dot, of how far apart ", " = сума по всіх крапках того, наскільки різні ")
                              : L(" = the sum, over every number, of how far apart ", " = сума по всіх числах того, наскільки різні "),
                          TextColour()},
                         {yours_number, kYours},
                         {L(" and ", " і "), TextColour()},
                         {theirs_number, kTheirs}});
            break;
        case ic::DistanceMetric::kCosine:
            WordFormula({{L("difference", "відмінність"), kResult},
                         {L(" = 1 − how much ", " = 1 − наскільки "), TextColour()},
                         {L("your picture", "ваша картинка"), kYours},
                         {L(" and ", " і "), TextColour()},
                         {L("its picture", "її картинка"), kTheirs},
                         {L(" point the same way", " «дивляться» в один бік"), TextColour()}});
            break;
    }
    ImGui::TextDisabled("%s", raw ? L("Same brightness at a dot adds nothing; the more two dots differ, the more they add.",
                                      "Однакова яскравість у крапці нічого не додає; що більше крапки різняться, то більше вони додають.")
                                    : L("Equal numbers add nothing; the more two numbers differ, the more they add.",
                                        "Однакові числа нічого не додають; що більше два числа різняться, то більше вони додають."));

    if (Details("knn_distance")) {
        DrawDistanceWorked(knn->StoredRows().data() + nearest.stored * knn->Columns(), knn->Params().metric);
        const bool agrees = std::abs(nearest.distance - static_cast<float>(DistanceOf(knn->StoredRows().data() + nearest.stored * knn->Columns(),
                                                                                      knn->Params().metric))) < 1e-3f * (1.0f + nearest.distance);
        Verdict(agrees, agrees ? L("The model measured the same distance.", "Модель виміряла ту саму відстань.")
                               : L("The model measured a different distance.", "Модель виміряла іншу відстань."));
    }
}

// --- k-NN 2: the most alike ----------------------------------------------------------------

void ExplainPanel::PageKnnNeighbours() {
    const auto* knn = dynamic_cast<const ic::KnnClassifier*>(active_.Model().get());
    if (neighbours_.empty() || knn == nullptr) {
        return;
    }
    Headline(Format(L("Of all %zu pictures it takes the %zu most alike. They are called neighbours.",
                      "З усіх %zu картинок вона бере %zu найсхожіших. Їх називають сусідами."),
                    knn->StoredLabels().size(), neighbours_.size())
                 .c_str());
    constexpr float kSide = 130.0f;
    const bool raw = kind_ == ic::FeatureKind::kRawPixels;
    if (!raw) {
        ImGui::BeginGroup();
        Card("yours", prepared_texture_, prepared_, kSide, L("yours", "ваша"), kYours, " ");
        DrawFingerprint("fp_yours", features_, knn_rebuilt_textures_.empty() ? nullptr : knn_rebuilt_textures_[0].get(), kSide, kYours, &prepared_texture_);
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 40.0f);
    }
    for (std::size_t i = 0; i < neighbours_.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0f, 28.0f);
        }
        ImGui::PushID(static_cast<int>(i));
        ImGui::BeginGroup();
        Card("neighbour", *neighbour_textures_[i], ic::Image{}, kSide, ClassName(neighbours_[i].label),
             neighbours_[i].label == prediction_.label ? kResult : kTheirs,
             Format(L("difference %.2f%s", "відмінність %.2f%s"), neighbours_[i].distance,
                    neighbour_augmented_[i] ? L(" (copy)", " (копія)") : "")
                 .c_str());
        if (!raw) {
            const std::size_t columns = knn->Columns();
            const std::vector<float> theirs(knn->StoredRows().begin() + static_cast<std::ptrdiff_t>(neighbours_[i].stored * columns),
                                            knn->StoredRows().begin() + static_cast<std::ptrdiff_t>((neighbours_[i].stored + 1) * columns));
            DrawFingerprint("fp", theirs, i + 1 < knn_rebuilt_textures_.size() ? knn_rebuilt_textures_[i + 1].get() : nullptr, kSide, kTheirs,
                            neighbour_textures_[i].get());
        }
        ImGui::EndGroup();
        ImGui::PopID();
    }
    if (!raw) {
        ImGui::TextDisabled(L("Under each picture: its fingerprint, %s. The neighbours are the pictures whose fingerprints are "
                              "most like yours.",
                              "Під кожною картинкою - її відбиток, %s. Сусіди - це картинки, чиї відбитки найсхожіші на ваш."),
                            FingerprintName());
    }
    if (!knn_far_.empty()) {
        ImGui::Spacing();
        ImGui::Spacing();
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.15f);
        ImGui::TextColored(kMuted, "%s", L("For comparison, the least alike:", "Для порівняння - найменш схожі:"));
        ImGui::PopFont();
        for (std::size_t i = 0; i < knn_far_.size(); ++i) {
            if (i > 0) {
                ImGui::SameLine(0.0f, 28.0f);
            }
            ImGui::PushID(static_cast<int>(i + 100));
            Card("far", *knn_far_textures_[i], ic::Image{}, 90.0f, ClassName(knn_far_[i].label), kMuted,
                 Format(L("difference %.2f", "відмінність %.2f"), knn_far_[i].distance).c_str());
            ImGui::PopID();
        }
    }
    ImGui::Spacing();
    ImGui::TextDisabled(L("How many neighbours to take is a setting: Neighbours (k) = %d.", "Скільки сусідів брати - налаштування: Neighbours (k) = %d."),
                        knn->Params().k);
    if (Details("knn_neighbours")) {
        WordFormula({{L("neighbours", "сусіди"), kResult},
                     {L(" = the k pictures with the smallest ", " = k картинок з найменшою "), TextColour()},
                     {L("difference", "відмінністю"), kResult}});
        for (std::size_t i = 0; i < neighbours_.size(); ++i) {
            ImGui::Text(L("%zu. class %s, difference %.4f, stored picture no. %zu", "%zu. клас %s, відмінність %.4f, збережена картинка № %zu"), i + 1,
                        ClassName(neighbours_[i].label), neighbours_[i].distance, neighbours_[i].stored + 1);
        }
    }
}

// --- k-NN 3: the vote ----------------------------------------------------------------------

void ExplainPanel::PageKnnVote() {
    const auto* knn = dynamic_cast<const ic::KnnClassifier*>(active_.Model().get());
    if (neighbours_.empty() || knn == nullptr) {
        return;
    }
    // The neighbours grouped by their class, the largest group first.
    std::vector<std::vector<std::size_t>> groups(prediction_.scores.size());
    for (std::size_t i = 0; i < neighbours_.size(); ++i) {
        const int label = neighbours_[i].label;
        if (label >= 0 && static_cast<std::size_t>(label) < groups.size()) {
            groups[static_cast<std::size_t>(label)].push_back(i);
        }
    }
    std::vector<std::size_t> order;
    for (std::size_t c = 0; c < groups.size(); ++c) {
        if (!groups[c].empty()) {
            order.push_back(c);
        }
    }
    // The answer first, then the rest by their votes.
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const bool a_wins = static_cast<int>(a) == prediction_.label;
        const bool b_wins = static_cast<int>(b) == prediction_.label;
        if (a_wins != b_wins) {
            return a_wins;
        }
        return prediction_.scores[a] > prediction_.scores[b];
    });
    std::string sentence = L("Each neighbour votes for its own class: ", "Кожен сусід голосує за свій клас: ");
    for (std::size_t i = 0; i < order.size(); ++i) {
        sentence += Format(L("%s%zu for %s", "%s%zu - за %s"), i > 0 ? ", " : "", groups[order[i]].size(), ClassName(static_cast<int>(order[i])));
    }
    sentence += ".";
    // A tie is settled by the model taking the first of the tied classes in its list.
    const float top = prediction_.scores[static_cast<std::size_t>(prediction_.label)];
    const auto tied = std::count_if(prediction_.scores.begin(), prediction_.scores.end(), [&](float score) { return score == top; });
    if (tied > 1) {
        sentence += Format(L(" A tie: the model then takes the class that comes first in its list, %s.",
                             " Нічия: тоді модель бере клас, що стоїть першим у її списку, - %s."),
                           ClassName(prediction_.label));
    }
    Headline(sentence.c_str());

    // One column per class that got votes, its voters stacked in it.
    constexpr float kSide = 80.0f;
    for (std::size_t g = 0; g < order.size(); ++g) {
        const std::size_t c = order[g];
        const bool winner = static_cast<int>(c) == prediction_.label;
        if (g > 0) {
            ImGui::SameLine(0.0f, 36.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.5f);
        ImGui::TextColored(winner ? kResult : kTheirs, "%s", ClassName(static_cast<int>(c)));
        ImGui::PopFont();
        ImGui::TextDisabled(L("%zu vote(s)", "голосів: %zu"), groups[c].size());
        for (std::size_t i : groups[c]) {
            ImGui::PushID(static_cast<int>(i));
            const ImVec4 box = Picture("voter", *neighbour_textures_[i], ic::Image{}, kSide);
            if (winner) {
                ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y - 2.0f), ImVec2(box.x + box.z + 2.0f, box.y + box.w + 2.0f),
                                                    ImGui::GetColorU32(kResult), 3.0f, 0, 2.0f);
            }
            ImGui::PopID();
        }
        ImGui::EndGroup();
    }
    ImGui::Spacing();
    ImGui::Spacing();
    Big(Format(L("Answer: %s", "Відповідь: %s"), ClassName(prediction_.label)).c_str(), kResult);
    if (true_label_ >= 0) {
        ImGui::TextColored(true_label_ == prediction_.label ? kGood : kBad, "%s",
                           true_label_ == prediction_.label ? L("That is right.", "Це правильно.")
                                                            : Format(L("Wrong: it is really %s.", "Помилка: насправді це %s."), ClassName(true_label_)).c_str());
    }
    if (Details("knn_vote")) {
        if (knn->Params().distance_weighted) {
            WordFormula({{L("vote of a neighbour", "голос сусіда"), kResult},
                         {" = 1 / ", TextColour()},
                         {L("its difference", "його відмінність"), kTheirs},
                         {L(":  a closer neighbour counts more", ":  ближчий сусід важить більше"), TextColour()}});
        } else {
            WordFormula({{L("every neighbour", "кожен сусід"), kTheirs}, {L(" = one vote", " = один голос"), TextColour()}});
        }
        for (std::size_t c : order) {
            ImGui::Text(L("%s: %.4g", "%s: %.4g"), ClassName(static_cast<int>(c)), prediction_.scores[c]);
        }
    }
}

}  // namespace gui
