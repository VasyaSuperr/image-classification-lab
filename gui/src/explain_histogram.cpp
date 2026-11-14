#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/preprocess.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>

namespace gui {

using namespace widgets;

namespace {

// The extractor's own arithmetic: 32 ranges of 8 brightness values each.
constexpr int kRanges = 32;
constexpr int kRangeWidth = 256 / kRanges;

int RangeOf(int value) {
    return std::min(value * kRanges / 256, kRanges - 1);
}

const ImU32 kLit = IM_COL32(255, 210, 60, 255);

ImU32 ChannelColour(int channel, int channels) {
    if (channels == 1) {
        return IM_COL32(200, 200, 210, 230);
    }
    const ImU32 colours[3] = {IM_COL32(240, 90, 90, 230), IM_COL32(90, 210, 110, 230), IM_COL32(90, 140, 250, 230)};
    return colours[channel % 3];
}

const char* ChannelName(int channel, int channels) {
    if (channels == 1) {
        return L("grey", "сірий");
    }
    const char* names[3] = {L("red", "червоний"), L("green", "зелений"), L("blue", "синій")};
    return names[channel % 3];
}

// One channel's 32 ranges as bars. Bars taller than cap are cut at the top and marked,
// so the black background, which holds most pixels, does not flatten every other bar.
// The selected range is outlined. Returns the range under the mouse, or -1.
int RangeBars(const char* id, const float* values, ImVec2 size, float cap, ImU32 colour, int selected) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float labels = ImGui::GetTextLineHeightWithSpacing();
    ImGui::InvisibleButton(id, ImVec2(size.x, size.y + labels));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + size.x, origin.y + size.y), ImGui::GetColorU32(ImGuiCol_FrameBg));
    const float bar = size.x / static_cast<float>(kRanges);
    for (int r = 0; r < kRanges; ++r) {
        const float left = origin.x + static_cast<float>(r) * bar;
        const bool cut = values[r] > cap;
        const float share = cap > 0.0f ? std::min(values[r], cap) / cap : 0.0f;
        const float top = origin.y + size.y * (1.0f - share);
        draw->AddRectFilled(ImVec2(left + 1.0f, top), ImVec2(left + bar - 1.0f, origin.y + size.y), colour);
        if (cut) {
            // Two slashes across the bar: it goes on above the frame.
            for (int k = 0; k < 2; ++k) {
                const float y = origin.y + 8.0f + static_cast<float>(k) * 5.0f;
                draw->AddLine(ImVec2(left, y + 3.0f), ImVec2(left + bar, y - 3.0f), ImGui::GetColorU32(ImGuiCol_WindowBg), 3.0f);
            }
        }
        if (r == selected) {
            draw->AddRect(ImVec2(left, origin.y), ImVec2(left + bar, origin.y + size.y), kLit, 0.0f, 0, 2.5f);
        }
        if (r % 4 == 0) {
            char label[16];
            std::snprintf(label, sizeof(label), "%d", r * kRangeWidth);
            draw->AddText(ImVec2(left, origin.y + size.y + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
        }
    }
    if (!ImGui::IsItemHovered()) {
        return -1;
    }
    return std::clamp(static_cast<int>((ImGui::GetIO().MousePos.x - origin.x) / bar), 0, kRanges - 1);
}

// The height to scale bars to: the tallest bar but one, with room, unless the tallest is
// not much above it anyway.
float BarCap(const float* values, int count) {
    std::vector<float> sorted(values, values + count);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    if (sorted.empty() || sorted.front() <= 0.0f) {
        return 1.0f;
    }
    const float second = sorted.size() > 1 ? sorted[1] : 0.0f;
    return sorted.front() > second * 2.0f && second > 0.0f ? second * 1.3f : sorted.front();
}

const ic::Text kPixelText = {
    "The colour histogram does not look at where a pixel is, only at how bright it is. The "
    "brightness scale 0..255 is cut into 32 equal ranges of 8 values each, and every pixel "
    "falls into exactly one of them. Press or drag on the picture to choose a pixel.",
    "Гістограма кольорів не дивиться, де піксель, - лише на те, наскільки він яскравий. Шкала "
    "яскравості 0..255 ділиться на 32 рівні діапазони по 8 значень, і кожен піксель потрапляє "
    "рівно в один із них. Натисніть або ведіть мишею по зображенню, щоб обрати піксель."};
const ic::Text kCountText = {
    "The same is done for every pixel: each adds 1 to its range. Then every count is divided "
    "by the number of pixels, so it becomes the share of the picture in that range, the same "
    "whatever the image size. Click or hover a bar to light its pixels up on the picture.",
    "Те саме робиться з кожним пікселем: кожен додає 1 у свій діапазон. Потім кожна кількість "
    "ділиться на число пікселів, і стає часткою зображення в цьому діапазоні - однаковою для "
    "будь-якого розміру зображення. Клацніть або наведіть на стовпчик, щоб підсвітити його "
    "пікселі на зображенні."};
const ic::Text kLostText = {
    "The histogram knows how many pixels of each brightness there are, but not where they "
    "are. So the shape is lost completely. Here is the proof on this image.",
    "Гістограма знає, скільки пікселів якої яскравості, але не знає, де вони. Тож форма "
    "втрачається повністю. Ось доказ на цьому зображенні."};

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildHistogram() {
    const int channels = std::max(1, prepared_.channels);
    hist_counts_.assign(static_cast<std::size_t>(channels * kRanges), 0);
    const std::size_t pixels = static_cast<std::size_t>(prepared_.width) * static_cast<std::size_t>(prepared_.height);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < channels; ++c) {
            hist_counts_[static_cast<std::size_t>(c * kRanges + RangeOf(prepared_.pixels[i * channels + c]))] += 1;
        }
    }

    // Start on the brightest pixel: on the background every step would be about zero.
    hist_pixel_x_ = 0;
    hist_pixel_y_ = 0;
    int brightest = -1;
    for (std::size_t i = 0; i < pixels; ++i) {
        int sum = 0;
        for (int c = 0; c < channels; ++c) {
            sum += prepared_.pixels[i * channels + c];
        }
        if (sum > brightest) {
            brightest = sum;
            hist_pixel_x_ = static_cast<int>(i % static_cast<std::size_t>(prepared_.width));
            hist_pixel_y_ = static_cast<int>(i / static_cast<std::size_t>(prepared_.width));
        }
    }
    const std::size_t at = (static_cast<std::size_t>(hist_pixel_y_) * prepared_.width + hist_pixel_x_) * channels;
    hist_channel_ = 0;
    hist_bin_ = at < prepared_.pixels.size() ? RangeOf(prepared_.pixels[at]) : 0;

    // The same pixels in random places: the seed is fixed so the picture does not change
    // from one look to the next.
    hist_shuffled_ = prepared_;
    std::vector<std::size_t> order(pixels);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::mt19937 rng(7);
    std::shuffle(order.begin(), order.end(), rng);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < channels; ++c) {
            hist_shuffled_.pixels[i * channels + c] = prepared_.pixels[order[i] * channels + c];
        }
    }
    hist_shuffled_texture_.Upload(hist_shuffled_);
    hist_shuffled_features_ = extractor_ ? extractor_->Transform(hist_shuffled_) : std::vector<float>{};

    // The dataset image of another class whose histogram is closest to this one: two
    // pictures the classifier can hardly tell apart.
    hist_rival_ = -1;
    hist_rival_label_ = -1;
    hist_rival_features_.clear();
    const ic::Dataset& dataset = dataset_.GetDataset();
    const int own = true_label_ >= 0 ? true_label_ : (has_prediction_ ? prediction_.label : -1);
    if (extractor_ && own >= 0) {
        float best = 0.0f;
        const std::size_t searched = std::min<std::size_t>(dataset.samples.size(), 5000);
        for (std::size_t i = 0; i < searched; ++i) {
            const ic::Sample& sample = dataset.samples[i];
            if (sample.label == own) {
                continue;
            }
            const std::vector<float> other = extractor_->Transform(ic::ApplyPreprocess(sample.image, spec_));
            if (other.size() != features_.size()) {
                continue;
            }
            float sum = 0.0f;
            for (std::size_t k = 0; k < other.size(); ++k) {
                sum += (other[k] - features_[k]) * (other[k] - features_[k]);
            }
            if (hist_rival_ < 0 || sum < best) {
                best = sum;
                hist_rival_ = static_cast<long long>(i);
                hist_rival_label_ = sample.label;
                hist_rival_features_ = other;
            }
        }
        hist_rival_distance_ = std::sqrt(best);
        if (hist_rival_ >= 0) {
            hist_rival_image_ = ic::ApplyPreprocess(dataset.samples[static_cast<std::size_t>(hist_rival_)].image, spec_);
            hist_rival_texture_.Upload(hist_rival_image_);
        }
    }
}

// --- Histogram 1: one pixel into its range --------------------------------------------------

void ExplainPanel::PageHistogramPixel() {
    Lead(kPixelText);
    const int channels = std::max(1, prepared_.channels);
    if (prepared_.Empty()) {
        return;
    }

    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec4 box = Picture("hist_pick", prepared_texture_, prepared_, 240.0f);
    const float pixel = box.z / static_cast<float>(std::max(1, prepared_.width));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        hist_pixel_x_ = std::clamp(static_cast<int>((mouse.x - box.x) / pixel), 0, prepared_.width - 1);
        hist_pixel_y_ = std::clamp(static_cast<int>((mouse.y - box.y) / pixel), 0, prepared_.height - 1);
        const std::size_t at = (static_cast<std::size_t>(hist_pixel_y_) * prepared_.width + hist_pixel_x_) * channels;
        hist_channel_ = 0;
        hist_bin_ = RangeOf(prepared_.pixels[at]);
    }
    const ImVec2 at_screen(box.x + static_cast<float>(hist_pixel_x_) * pixel, box.y + static_cast<float>(hist_pixel_y_) * pixel);
    draw->AddRect(ImVec2(at_screen.x - 1.0f, at_screen.y - 1.0f), ImVec2(at_screen.x + pixel + 1.0f, at_screen.y + pixel + 1.0f),
                  kLit, 0.0f, 0, 2.0f);

    const std::size_t at = (static_cast<std::size_t>(hist_pixel_y_) * prepared_.width + hist_pixel_x_) * channels;
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    ImGui::Text(L("Pixel %d, %d", "Піксель %d, %d"), hist_pixel_x_, hist_pixel_y_);
    ImGui::Spacing();
    char text[256];
    for (int c = 0; c < channels; ++c) {
        const int value = prepared_.pixels[at + static_cast<std::size_t>(c)];
        const int range = RangeOf(value);
        if (channels == 1) {
            std::snprintf(text, sizeof(text), L("brightness %d", "яскравість %d"), value);
        } else {
            std::snprintf(text, sizeof(text), L("%s: %d", "%s: %d"), ChannelName(c, channels), value);
        }
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(ChannelColour(c, channels) | IM_COL32_A_MASK), "%s", text);
        std::snprintf(text, sizeof(text),
                      L("range = %d / 8 = %.3f -> whole part %d\n      -> range %d of 32 (%d-%d)",
                        "діапазон = %d / 8 = %.3f -> ціла частина %d\n         -> діапазон %d із 32 (%d-%d)"),
                      value, static_cast<float>(value) / static_cast<float>(kRangeWidth), range, range + 1,
                      range * kRangeWidth, range * kRangeWidth + kRangeWidth - 1);
        Formula(text);
    }
    if (channels == 3) {
        Note({"A colour model counts each channel separately: one pixel adds 1 to a red range, 1 to "
              "a green range and 1 to a blue range.",
              "Кольорова модель рахує кожен канал окремо: один піксель додає 1 у діапазон червоного, "
              "1 у діапазон зеленого і 1 у діапазон синього."});
    }
    ImGui::EndGroup();

    // The scale itself: 32 ranges, each filled with its own brightness, the pixel's marked.
    ImGui::Spacing();
    ImGui::Text("%s", L("The scale of 32 ranges (numbers under it: where each range starts):",
                        "Шкала з 32 діапазонів (числа під нею - де кожен діапазон починається):"));
    const float width = std::max(320.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 760.0f));
    const float cell = width / static_cast<float>(kRanges);
    for (int c = 0; c < channels; ++c) {
        const int value = prepared_.pixels[at + static_cast<std::size_t>(c)];
        const int range = RangeOf(value);
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const float height = 26.0f;
        ImGui::Dummy(ImVec2(width, height + ImGui::GetTextLineHeightWithSpacing()));
        for (int r = 0; r < kRanges; ++r) {
            const float level = (static_cast<float>(r) + 0.5f) / static_cast<float>(kRanges);
            ImVec4 fill(level, level, level, 1.0f);
            if (channels == 3) {
                fill = ImVec4(c == 0 ? level : 0.08f, c == 1 ? level : 0.08f, c == 2 ? level : 0.08f, 1.0f);
            }
            const ImVec2 from(origin.x + static_cast<float>(r) * cell, origin.y);
            draw->AddRectFilled(from, ImVec2(from.x + cell, from.y + height), ImGui::GetColorU32(fill));
            draw->AddRect(from, ImVec2(from.x + cell, from.y + height), IM_COL32(70, 80, 110, 200));
            if (r % 4 == 0) {
                char label[16];
                std::snprintf(label, sizeof(label), "%d", r * kRangeWidth);
                draw->AddText(ImVec2(from.x + 1.0f, origin.y + height + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
            }
        }
        const ImVec2 from(origin.x + static_cast<float>(range) * cell, origin.y);
        draw->AddRect(ImVec2(from.x - 1.0f, from.y - 1.0f), ImVec2(from.x + cell + 1.0f, from.y + height + 1.0f), kLit, 0.0f, 0, 3.0f);
        std::snprintf(text, sizeof(text), "%d", range + 1);
        draw->AddText(ImVec2(from.x + (cell - ImGui::CalcTextSize(text).x) * 0.5f, from.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                      range > kRanges / 2 ? IM_COL32(20, 20, 30, 255) : IM_COL32(255, 230, 120, 255), text);
    }
    Note({"Next, the same is done with every pixel, and the counts are what the classifier gets.",
          "Далі те саме робиться з кожним пікселем, і підраховані кількості - це те, що отримає класифікатор."});
}

// --- Histogram 2: counting all of them ------------------------------------------------------

void ExplainPanel::PageHistogramCount() {
    Lead(kCountText);
    const int channels = std::max(1, prepared_.channels);
    const int bins = static_cast<int>(features_.size()) / channels;
    if (prepared_.Empty() || bins != kRanges || hist_counts_.size() != features_.size()) {
        return;
    }
    const int pixels = prepared_.width * prepared_.height;
    ImDrawList* draw = ImGui::GetWindowDrawList();

    // The picture with the pixels of the chosen range lit up.
    ImGui::BeginGroup();
    const ImVec4 box = Picture("hist_lit", prepared_texture_, prepared_, 220.0f);
    const float pixel = box.z / static_cast<float>(std::max(1, prepared_.width));
    for (int y = 0; y < prepared_.height; ++y) {
        for (int x = 0; x < prepared_.width; ++x) {
            const std::size_t at = (static_cast<std::size_t>(y) * prepared_.width + x) * channels + static_cast<std::size_t>(hist_channel_);
            if (RangeOf(prepared_.pixels[at]) == hist_bin_) {
                const ImVec2 from(box.x + static_cast<float>(x) * pixel, box.y + static_cast<float>(y) * pixel);
                draw->AddRectFilled(from, ImVec2(from.x + pixel, from.y + pixel), IM_COL32(255, 200, 40, 170));
            }
        }
    }
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + box.z);
    char text[320];
    if (HelpLanguage() == ic::Language::kUkrainian) {
        std::snprintf(text, sizeof(text), "жовтим - пікселі, що потрапили в діапазон %d (%d-%d)%s%s", hist_bin_ + 1,
                      hist_bin_ * kRangeWidth, hist_bin_ * kRangeWidth + kRangeWidth - 1, channels == 3 ? ", канал " : "",
                      channels == 3 ? ChannelName(hist_channel_, channels) : "");
    } else {
        std::snprintf(text, sizeof(text), "yellow: the pixels that fell into range %d (%d-%d)%s%s", hist_bin_ + 1,
                      hist_bin_ * kRangeWidth, hist_bin_ * kRangeWidth + kRangeWidth - 1, channels == 3 ? ", channel " : "",
                      channels == 3 ? ChannelName(hist_channel_, channels) : "");
    }
    ImGui::TextDisabled("%s", text);
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    // A row of bars per channel; hover lights a range up for the moment, a click keeps it.
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    const float width = std::max(300.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 640.0f));
    const float height = channels == 1 ? 150.0f : 70.0f;
    bool cut_any = false;
    for (int c = 0; c < channels; ++c) {
        const float* values = features_.data() + c * kRanges;
        const float cap = BarCap(values, kRanges);
        cut_any = cut_any || *std::max_element(values, values + kRanges) > cap;
        if (channels == 3) {
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(ChannelColour(c, channels) | IM_COL32_A_MASK), "%s", ChannelName(c, channels));
        }
        ImGui::PushID(c);
        const int hovered = RangeBars("bars", values, ImVec2(width, height), cap, ChannelColour(c, channels),
                                      c == hist_channel_ ? hist_bin_ : -1);
        if (hovered >= 0) {
            hist_channel_ = c;
            hist_bin_ = hovered;
            const int index = c * kRanges + hovered;
            ImGui::SetTooltip(L("range %d (%d-%d): %d pixels, share %.4f", "діапазон %d (%d-%d): %d пікселів, частка %.4f"),
                              hovered + 1, hovered * kRangeWidth, hovered * kRangeWidth + kRangeWidth - 1,
                              hist_counts_[static_cast<std::size_t>(index)], features_[static_cast<std::size_t>(index)]);
        }
        ImGui::PopID();
    }
    ImGui::TextDisabled("%s", L("dark on the left, bright on the right", "темне ліворуч, світле праворуч"));
    if (cut_any) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
        ImGui::TextDisabled("%s", L("A bar crossed by two slashes is cut: it is far taller (usually the black background) and "
                                    "at full height would flatten the others. Hover it for its value.",
                                    "Стовпчик із двома рисками обрізано: він набагато вищий (зазвичай це чорне тло), і "
                                    "в повну висоту сплющив би решту. Наведіть на нього, щоб побачити значення."));
        ImGui::PopTextWrapPos();
    }
    ImGui::EndGroup();

    // The chosen range, worked out.
    ImGui::Spacing();
    const int index = hist_channel_ * kRanges + hist_bin_;
    const int count = hist_counts_[static_cast<std::size_t>(index)];
    std::snprintf(text, sizeof(text),
                  L("range %d: %d pixels -> share = %d / %d = %.4f -> this is number x%d",
                    "діапазон %d: %d пікселів -> частка = %d / %d = %.4f -> це число x%d"),
                  hist_bin_ + 1, count, count, pixels, static_cast<float>(count) / static_cast<float>(pixels), index + 1);
    Formula(text);
    if (std::abs(static_cast<float>(count) / static_cast<float>(pixels) - features_[static_cast<std::size_t>(index)]) < 1e-6f) {
        ImGui::TextColored(kGood, L("The same as number x%d the classifier gets: %.4f", "Те саме, що число x%d, яке отримує класифікатор: %.4f"),
                           index + 1, features_[static_cast<std::size_t>(index)]);
    }

    float sum = 0.0f;
    for (int r = 0; r < kRanges; ++r) {
        sum += features_[static_cast<std::size_t>(hist_channel_ * kRanges + r)];
    }
    std::snprintf(text, sizeof(text), L("all 32 shares add up to %.3f: every pixel fell into exactly one range",
                                        "усі 32 частки в сумі дають %.3f: кожен піксель потрапив рівно в один діапазон"),
                  sum);
    Fact(L("Check:", "Перевірка:"), text, kGood);
    std::snprintf(text, sizeof(text), L("%d channel(s) x 32 ranges = %zu numbers", "%d канал(и) x 32 діапазони = %zu чисел"),
                  channels, features_.size());
    Fact(L("Features:", "Ознаки:"), text);
    if (channels == 3 && prepared_.channels == 3) {
        bool grey = true;
        for (std::size_t i = 0; i + 2 < prepared_.pixels.size() && grey; i += 3) {
            grey = prepared_.pixels[i] == prepared_.pixels[i + 1] && prepared_.pixels[i] == prepared_.pixels[i + 2];
        }
        if (grey) {
            Note({"This picture is black and white, so its red, green and blue histograms are identical.",
                  "Ця картинка чорно-біла, тож гістограми червоного, зеленого і синього однакові."});
        }
    }
}

// --- Histogram 3: what it cannot see --------------------------------------------------------

void ExplainPanel::PageHistogramLost() {
    Lead(kLostText);
    if (prepared_.Empty()) {
        return;
    }
    const float side = 150.0f;
    Captioned("hist_original", prepared_texture_, prepared_, side, L("this image", "це зображення"));
    ImGui::SameLine(0.0f, 16.0f);
    Captioned("hist_shuffled", hist_shuffled_texture_, hist_shuffled_, side,
              L("the same pixels, shuffled at random", "ті самі пікселі, перемішані випадково"));
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    std::size_t equal = 0;
    for (std::size_t i = 0; i < features_.size() && i < hist_shuffled_features_.size(); ++i) {
        equal += features_[i] == hist_shuffled_features_[i] ? 1 : 0;
    }
    char text[320];
    ImGui::Dummy(ImVec2(0.0f, 20.0f));
    std::snprintf(text, sizeof(text), L("Histograms: %zu of %zu numbers equal", "Гістограми: %zu з %zu чисел однакові"), equal,
                  features_.size());
    Big(text, equal == features_.size() ? kGood : kWarn);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", L("Not a single pixel changed its brightness, only its place, and the histogram does not see places. "
                                "For the classifier these two pictures are one and the same.",
                                "Жоден піксель не змінив яскравості - лише місце, а місць гістограма не бачить. "
                                "Для класифікатора ці дві картинки - одне й те саме."));
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    if (hist_rival_ < 0 || hist_rival_features_.size() != features_.size()) {
        return;
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Text("%s", L("And a real image from the dataset: of another class, with the histogram closest to this one's:",
                        "І справжнє зображення з набору: іншого класу, з гістограмою, найближчою до цієї:"));
    const int own = true_label_ >= 0 ? true_label_ : prediction_.label;
    std::snprintf(text, sizeof(text), L("this image, class %s", "це зображення, клас %s"), ClassName(own));
    Captioned("hist_this", prepared_texture_, prepared_, side, text);
    ImGui::SameLine(0.0f, 16.0f);
    char rival[256];
    std::snprintf(rival, sizeof(rival), L("dataset row %lld, class %s", "рядок набору %lld, клас %s"), hist_rival_,
                  ClassName(hist_rival_label_));
    Captioned("hist_rival", hist_rival_texture_, hist_rival_image_, side, rival);

    // Both histograms (the first channel) on one scale.
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    const float width = std::max(260.0f, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 420.0f));
    // Each histogram's own cap, the larger one for both: joined, the two backgrounds would
    // set the scale and flatten everything else.
    const float cap = std::max(BarCap(features_.data(), kRanges), BarCap(hist_rival_features_.data(), kRanges));
    ImGui::TextDisabled("%s", L("histogram of this image", "гістограма цього зображення"));
    RangeBars("hist_this_bars", features_.data(), ImVec2(width, 50.0f), cap, IM_COL32(200, 200, 210, 230), -1);
    ImGui::TextDisabled("%s", L("histogram of the other", "гістограма іншого"));
    RangeBars("hist_rival_bars", hist_rival_features_.data(), ImVec2(width, 50.0f), cap, IM_COL32(230, 190, 90, 230), -1);
    ImGui::EndGroup();

    ImGui::Spacing();
    std::snprintf(text, sizeof(text),
                  L("distance between the histograms = %.4f: the shapes differ, the counts barely do",
                    "відстань між гістограмами = %.4f: форми різні, а кількості майже ні"),
                  hist_rival_distance_);
    Fact(L("Euclidean:", "Евклідова:"), text);
    if (ModelIsFromLastRun()) {
        std::snprintf(text, sizeof(text), L("%.1f%% of the images it was tested on", "%.1f%% зображень, на яких її перевіряли"),
                      training_.LastResult().evaluation.accuracy * 100.0f);
        Fact(L("This model got right:", "Ця модель вгадала:"), text, kWarn);
    }
    Note({"That is why the histogram does poorly on digits, where the class is in the shape, and well where the "
          "class shows in the colours themselves: sky, grass, snow.",
          "Тому гістограма погано працює на цифрах, де клас - у формі, і добре там, де клас видно за самими "
          "кольорами: небо, трава, сніг."});
}

}  // namespace gui
