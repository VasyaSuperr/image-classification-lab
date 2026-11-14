// MLP against CNN on the picture being explained, moved sideways. The two networks differ
// in how they look at a picture, and moving it is where that difference shows: an MLP
// neuron has one weight per place, so a moved stroke lands on other weights; a CNN filter
// is one small window slid over every place, so its map simply moves with the stroke.
// Everything shown is measured on this picture with an MLP and a CNN trained side by side
// on the same images (NetworkComparison), never drawn by hand.
#include "explain_panel.h"

#include "explain_widgets.h"

#include "help.h"

#include "ic/cnn.h"
#include "ic/explain.h"
#include "ic/mlp.h"
#include "ic/preprocess.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gui {

using namespace widgets;

namespace {

const ImVec4 kMlpColour(1.0f, 0.62f, 0.25f, 1.0f);
const ImVec4 kCnnColour(0.45f, 0.75f, 1.0f, 1.0f);

int MaxShift(int size) {
    return std::max(1, size / 4);
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return aa > 0.0 && bb > 0.0 ? dot / std::sqrt(aa * bb) : 1.0;
}

// A small picture made larger by repeating each dot, so a 3x3 filter shows as 9 sharp
// squares instead of the blur that smooth scaling turns it into.
ic::Image Enlarge(const ic::Image& image, int factor) {
    ic::Image result;
    result.width = image.width * factor;
    result.height = image.height * factor;
    result.channels = image.channels;
    result.pixels.resize(static_cast<std::size_t>(result.width) * result.height * result.channels);
    for (int y = 0; y < result.height; ++y) {
        for (int x = 0; x < result.width; ++x) {
            for (int c = 0; c < image.channels; ++c) {
                result.pixels[(static_cast<std::size_t>(y) * result.width + x) * image.channels + c] =
                    image.pixels[(static_cast<std::size_t>(y / factor) * image.width + x / factor) * image.channels + c];
            }
        }
    }
    return result;
}

ic::Prediction Answer(const ic::ExperimentResult& network, const ic::Image& image) {
    const std::vector<float> features = network.extractor->Transform(image);
    return network.model->Predict(features.data(), features.size());
}

float Probability(const ic::Prediction& prediction, int label) {
    return label >= 0 && static_cast<std::size_t>(label) < prediction.scores.size()
               ? prediction.scores[static_cast<std::size_t>(label)]
               : 0.0f;
}

}  // namespace

// --- State ---------------------------------------------------------------------------------

void ExplainPanel::BuildShiftBase() {
    const ic::ExperimentResult& mlp_run = comparison_.Mlp();
    const ic::ExperimentResult& cnn_run = comparison_.Cnn();
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(mlp_run.model.get());
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(cnn_run.model.get());
    if (mlp == nullptr || cnn == nullptr || !mlp_run.extractor || !cnn_run.extractor) {
        return;
    }
    shift_base_serial_ = image_serial_;
    shift_base_model_ = mlp;
    shift_moved_x_ = 1 << 20;

    const ic::PreprocessSpec& spec = comparison_.Preprocess();
    shift_base_ = ic::ApplyPreprocess(input_, spec);
    shift_base_texture_.Upload(shift_base_);

    // The true class only for a picture of the open dataset: the two networks were
    // trained on its classes. And whether it was one of their training pictures: they
    // took the first images of every class and held a fifth of them out.
    const ic::Dataset& dataset = dataset_.GetDataset();
    shift_truth_ = -1;
    shift_seen_ = false;
    if (source_ == Source::kHeldOut && row_ < dataset.samples.size()) {
        shift_truth_ = dataset.samples[row_].label;
        // Walk the dataset as the sample was taken, counting where this row lands in it.
        std::vector<std::size_t> taken(dataset.class_names.size(), 0);
        std::size_t index = 0;
        bool in_sample = false;
        for (std::size_t i = 0; i <= row_; ++i) {
            const auto label = static_cast<std::size_t>(std::max(0, dataset.samples[i].label));
            const bool kept = label < taken.size() && taken[label]++ < NetworkComparison::kPerClass;
            if (i == row_) {
                in_sample = kept;
            } else if (kept) {
                ++index;
            }
        }
        shift_seen_ = in_sample && std::find(mlp_run.model_train_rows.begin(), mlp_run.model_train_rows.end(), index) !=
                                       mlp_run.model_train_rows.end();
    }

    // The probability of one class at every sideways shift: the true one when known,
    // otherwise each network's own answer on the unmoved picture.
    const ic::Prediction mlp_base = Answer(mlp_run, shift_base_);
    const ic::Prediction cnn_base = Answer(cnn_run, shift_base_);
    shift_class_mlp_ = shift_truth_ >= 0 ? shift_truth_ : mlp_base.label;
    shift_class_cnn_ = shift_truth_ >= 0 ? shift_truth_ : cnn_base.label;
    const int reach = MaxShift(spec.size);
    shift_curve_mlp_.clear();
    shift_curve_cnn_.clear();
    for (int dx = -reach; dx <= reach; ++dx) {
        const ic::Image moved = ic::Shift(shift_base_, dx, 0);
        shift_curve_mlp_.push_back(Probability(Answer(mlp_run, moved), shift_class_mlp_));
        shift_curve_cnn_.push_back(Probability(Answer(cnn_run, moved), shift_class_cnn_));
    }

    // The MLP neuron that reacts most to the unmoved picture, and its weights.
    const std::vector<float> features = mlp_run.extractor->Transform(shift_base_);
    const std::vector<std::vector<float>> trace = mlp->Trace(features.data());
    shift_hidden_base_ = trace.size() >= 3 ? trace[1] : std::vector<float>{};
    if (!shift_hidden_base_.empty()) {
        shift_neuron_ = static_cast<std::size_t>(
            std::distance(shift_hidden_base_.begin(), std::max_element(shift_hidden_base_.begin(), shift_hidden_base_.end())));
        shift_neuron_base_ = shift_hidden_base_[shift_neuron_];
        const ic::MlpClassifier::Layer& first = mlp->Layers().front();
        const auto begin = first.weights.begin() + static_cast<std::ptrdiff_t>(shift_neuron_ * first.inputs);
        shift_neuron_texture_.Upload(ic::WeightsToHeatmap(std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(first.inputs)),
                                                          spec.size, spec.Channels()));
    }

    // The CNN filter whose map is strongest on the unmoved picture.
    const std::vector<float> cnn_features = cnn_run.extractor->Transform(shift_base_);
    const ic::CnnClassifier::Trace cnn_trace = cnn->TraceForward(cnn_features.data());
    shift_maps_base_ = cnn_trace.conv_first;
    const ic::CnnClassifier::ConvLayer& conv = cnn->First();
    const auto plane = static_cast<std::size_t>(cnn_trace.size) * static_cast<std::size_t>(cnn_trace.size);
    double best = -1.0;
    for (int f = 0; f < conv.filters; ++f) {
        const auto start = shift_maps_base_.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(f) * plane);
        const double sum = std::accumulate(start, start + static_cast<std::ptrdiff_t>(plane), 0.0);
        if (sum > best) {
            best = sum;
            shift_filter_ = f;
        }
    }
    const std::size_t filter_size = static_cast<std::size_t>(conv.in_channels) * static_cast<std::size_t>(conv.kernel * conv.kernel);
    shift_filter_texture_.Upload(Enlarge(ic::FilterToImage(conv.weights.data() + static_cast<std::size_t>(shift_filter_) * filter_size,
                                                           conv.in_channels, conv.kernel),
                                         20));
    shift_map_base_texture_.Upload(
        ic::PlaneToImage(shift_maps_base_.data() + static_cast<std::size_t>(shift_filter_) * plane, cnn_trace.size));
}

void ExplainPanel::BuildShiftMoved() {
    shift_moved_x_ = shift_x_;
    shift_moved_y_ = shift_y_;
    const ic::ExperimentResult& mlp_run = comparison_.Mlp();
    const ic::ExperimentResult& cnn_run = comparison_.Cnn();
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(mlp_run.model.get());
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(cnn_run.model.get());
    if (mlp == nullptr || cnn == nullptr) {
        return;
    }
    shift_moved_ = ic::Shift(shift_base_, shift_x_, shift_y_);
    shift_moved_texture_.Upload(shift_moved_);
    shift_mlp_answer_ = Answer(mlp_run, shift_moved_);
    shift_cnn_answer_ = Answer(cnn_run, shift_moved_);

    // MLP: the hidden layer of the moved picture against the unmoved one's. Its neurons
    // have no places, so there is nothing to move back.
    const std::vector<float> features = mlp_run.extractor->Transform(shift_moved_);
    const std::vector<std::vector<float>> trace = mlp->Trace(features.data());
    const std::vector<float> hidden = trace.size() >= 3 ? trace[1] : std::vector<float>{};
    shift_mlp_similarity_ = static_cast<float>(Cosine(hidden, shift_hidden_base_));
    shift_neuron_moved_ = shift_neuron_ < hidden.size() ? hidden[shift_neuron_] : 0.0f;

    // CNN: the maps of the moved picture against the unmoved one's, moved by the same
    // amount. Places within a pixel of the edge are left out: there the filter reaches
    // past the picture, and what slid in from outside is background, not the stroke.
    const std::vector<float> cnn_features = cnn_run.extractor->Transform(shift_moved_);
    const ic::CnnClassifier::Trace trace_moved = cnn->TraceForward(cnn_features.data());
    const int size = trace_moved.size;
    const auto plane = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    std::vector<float> moved_maps;
    std::vector<float> base_maps;
    const int filters = cnn->First().filters;
    for (int f = 0; f < filters; ++f) {
        for (int y = 1; y + 1 < size; ++y) {
            for (int x = 1; x + 1 < size; ++x) {
                const int from_x = x - shift_x_;
                const int from_y = y - shift_y_;
                if (from_x < 1 || from_y < 1 || from_x + 1 >= size || from_y + 1 >= size) {
                    continue;
                }
                moved_maps.push_back(trace_moved.conv_first[static_cast<std::size_t>(f) * plane +
                                                            static_cast<std::size_t>(y) * size + x]);
                base_maps.push_back(shift_maps_base_[static_cast<std::size_t>(f) * plane +
                                                     static_cast<std::size_t>(from_y) * size + from_x]);
            }
        }
    }
    shift_cnn_similarity_ = static_cast<float>(Cosine(moved_maps, base_maps));
    shift_map_moved_texture_.Upload(
        ic::PlaneToImage(trace_moved.conv_first.data() + static_cast<std::size_t>(shift_filter_) * plane, size));
}

// --- The page --------------------------------------------------------------------------------

void ExplainPanel::DrawShiftCurves(float width, float height) {
    const int reach = MaxShift(comparison_.Preprocess().size);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float labels = ImGui::GetTextLineHeightWithSpacing();
    ImGui::Dummy(ImVec2(width, height + labels));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + height), ImGui::GetColorU32(ImGuiCol_FrameBg), 4.0f);
    const auto at = [&](int index, float value) {
        return ImVec2(origin.x + width * static_cast<float>(index) / static_cast<float>(2 * reach),
                      origin.y + height * (1.0f - std::clamp(value, 0.0f, 1.0f)));
    };
    // Half-way line: above it the network still holds to the class.
    draw->AddLine(ImVec2(origin.x, origin.y + height * 0.5f), ImVec2(origin.x + width, origin.y + height * 0.5f),
                  IM_COL32(120, 125, 145, 120));
    // The current shift.
    const float now = origin.x + width * static_cast<float>(shift_x_ + reach) / static_cast<float>(2 * reach);
    draw->AddLine(ImVec2(now, origin.y), ImVec2(now, origin.y + height), IM_COL32(255, 210, 60, 200), 2.0f);
    for (const auto& [curve, colour] : {std::pair{&shift_curve_mlp_, kMlpColour}, std::pair{&shift_curve_cnn_, kCnnColour}}) {
        for (std::size_t i = 0; i + 1 < curve->size(); ++i) {
            draw->AddLine(at(static_cast<int>(i), (*curve)[i]), at(static_cast<int>(i + 1), (*curve)[i + 1]), ImGui::GetColorU32(colour), 3.0f);
        }
        for (std::size_t i = 0; i < curve->size(); ++i) {
            draw->AddCircleFilled(at(static_cast<int>(i), (*curve)[i]), 3.5f, ImGui::GetColorU32(colour));
        }
    }
    for (int dx = -reach; dx <= reach; dx += std::max(1, reach / 4)) {
        char label[16];
        std::snprintf(label, sizeof(label), "%+d", dx);
        const ImVec2 point = at(dx + reach, 0.0f);
        const float label_width = ImGui::CalcTextSize(label).x;
        draw->AddText(ImVec2(std::clamp(point.x - label_width * 0.5f, origin.x, origin.x + width - label_width), origin.y + height + 2.0f),
                      ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
    }
    draw->AddText(ImVec2(origin.x + 4.0f, origin.y + 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), "100%");
    draw->AddText(ImVec2(origin.x + 4.0f, origin.y + height - ImGui::GetTextLineHeight() - 2.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), "0%");
}

void ExplainPanel::PageShift() {
    Headline(L("An MLP and a CNN are both neural networks. They differ in how they look at a picture, and the easiest way to "
               "see it is to move the picture a little to one side.",
               "MLP і CNN - обидві нейронні мережі. Різняться вони тим, як дивляться на картинку, і найлегше це побачити, "
               "якщо трохи зсунути картинку вбік."));

    const ic::Dataset& dataset = dataset_.GetDataset();
    comparison_.Forget(dataset, dataset_.Spec());
    if (!comparison_.Ready()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("For a fair comparison both networks must have learned from the same pictures. The program "
                                 "will train an MLP and a CNN, with the default settings, on the open dataset, and then show "
                                 "how each of them sees this picture. The model you trained does not change.",
                                 "Для чесного порівняння обидві мережі мають навчитися на тих самих картинках. Програма "
                                 "навчить MLP і CNN зі стандартними налаштуваннями на відкритому наборі, а потім покаже, як "
                                 "кожна з них бачить цю картинку. Ваша навчена модель не зміниться."));
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (comparison_.Running()) {
            ImGui::ProgressBar(comparison_.Progress(), ImVec2(360.0f, 0.0f));
            ImGui::TextDisabled(L("Training on %zu pictures: the MLP takes seconds, the CNN up to a few minutes.",
                                  "Навчання на %zu картинках: MLP - секунди, CNN - до кількох хвилин."),
                                comparison_.Images());
        } else {
            if (dataset.Empty()) {
                ImGui::TextDisabled("%s", L("Open a dataset first.", "Спершу відкрийте набір даних."));
            } else if (ImGui::Button(L("Train an MLP and a CNN for the comparison", "Навчити MLP і CNN для порівняння"))) {
                comparison_.Start(dataset, dataset_.Spec(), training_.Spec().thread_count);
            }
            if (!comparison_.Error().empty()) {
                ImGui::TextColored(kBad, "%s", comparison_.Error().c_str());
            }
        }
        return;
    }

    if (shift_base_serial_ != image_serial_ || shift_base_model_ != comparison_.Mlp().model.get()) {
        BuildShiftBase();
    }
    const int reach = MaxShift(comparison_.Preprocess().size);
    shift_x_ = std::clamp(shift_x_, -reach, reach);
    shift_y_ = std::clamp(shift_y_, -reach, reach);
    if (shift_moved_x_ != shift_x_ || shift_moved_y_ != shift_y_) {
        BuildShiftMoved();
    }

    // Moving the picture.
    ImGui::SetNextItemWidth(260.0f);
    ImGui::SliderInt(L("right (+) or left (-), dots", "вправо (+) чи вліво (-), крапок"), &shift_x_, -reach, reach);
    ImGui::SetNextItemWidth(260.0f);
    ImGui::SliderInt(L("down (+) or up (-), dots", "вниз (+) чи вгору (-), крапок"), &shift_y_, -reach, reach);
    ImGui::Spacing();

    constexpr float kSide = 150.0f;
    Card("shift_base", shift_base_texture_, shift_base_, kSide, L("your picture", "ваша картинка"), TextColour());
    ImGui::SameLine(0.0f, 20.0f);
    Card("shift_moved", shift_moved_texture_, shift_moved_, kSide,
         Format(L("moved %+d, %+d", "зсунута %+d, %+d"), shift_x_, shift_y_).c_str(), kAccent);
    ImGui::SameLine(0.0f, 28.0f);
    ImGui::BeginGroup();
    const auto answer_line = [&](const char* name, const ImVec4& colour, const ic::Prediction& answer) {
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.3f);
        ImGui::TextColored(colour, "%s", name);
        ImGui::SameLine();
        const bool right = shift_truth_ < 0 || answer.label == shift_truth_;
        ImGui::TextColored(right ? kGood : kBad, L("says %s, %.0f%% sure", "каже %s, впевнена на %.0f%%"), ClassName(answer.label),
                           Probability(answer, answer.label) * 100.0f);
        ImGui::PopFont();
    };
    ImGui::Dummy(ImVec2(0.0f, 24.0f));
    ImGui::TextDisabled("%s", L("On the moved picture:", "На зсунутій картинці:"));
    answer_line("MLP", kMlpColour, shift_mlp_answer_);
    answer_line("CNN", kCnnColour, shift_cnn_answer_);
    if (shift_truth_ >= 0) {
        ImGui::TextDisabled(L("The right answer is %s.", "Правильна відповідь - %s."), ClassName(shift_truth_));
    }
    ImGui::EndGroup();

    // How each of them looks.
    if (ImGui::BeginTable("shift_two", 2, ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
        ImGui::TextColored(kMlpColour, "%s", L("MLP: one weight for every dot", "MLP: своя вага для кожної крапки"));
        ImGui::PopFont();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("Each neuron of an MLP looks at the whole picture at once and has its own weight for every dot. "
                                 "Below are the weights of the neuron that reacts most to your picture: red where it wants a bright dot, "
                                 "blue where it wants a dark one. The moved picture is laid over them.",
                                 "Кожен нейрон MLP дивиться на всю картинку одразу і має свою вагу для кожної крапки. Нижче - "
                                 "ваги нейрона, який найсильніше реагує на вашу картинку: червоне - тут він чекає світлу крапку, "
                                 "синє - темну. Зверху накладено зсунуту картинку."));
        ImGui::PopTextWrapPos();
        const ImVec4 box = Picture("shift_neuron", shift_neuron_texture_, ic::Image{}, kSide);
        if (shift_moved_texture_.Valid()) {
            ImGui::GetWindowDrawList()->AddImage(static_cast<ImTextureID>(shift_moved_texture_.Id()), ImVec2(box.x, box.y),
                                                 ImVec2(box.x + box.z, box.y + box.w), ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                                                 IM_COL32(255, 255, 255, 110));
        }
        ImGui::Text(L("This neuron: %.2f on your picture, %.2f on the moved one", "Цей нейрон: %.2f на вашій картинці, %.2f на зсунутій"),
                    shift_neuron_base_, shift_neuron_moved_);
        Meter("shift_mlp_meter", shift_mlp_similarity_, "0%",
              Format(L("neurons alike: %.0f%%", "нейрони схожі: %.0f%%"), shift_mlp_similarity_ * 100.0f).c_str(), kMlpColour,
              std::min(ImGui::GetContentRegionAvail().x - 10.0f, 320.0f));

        ImGui::TableNextColumn();
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
        ImGui::TextColored(kCnnColour, "%s", L("CNN: one small window slid everywhere", "CNN: одне маленьке віконце всюди"));
        ImGui::PopFont();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("A CNN filter is a window of 3x3 dots, slid over every place of the picture: the same window "
                                 "looks for the same thing everywhere. Below: the filter that reacts most to your picture, and what "
                                 "it found before and after the move: the map simply moved with the picture.",
                                 "Фільтр CNN - віконце 3x3 крапки, яке проводять по кожному місцю картинки: те саме віконце "
                                 "всюди шукає те саме. Нижче - фільтр, що найсильніше реагує на вашу картинку, і що він знайшов "
                                 "до і після зсуву: карта просто зсунулась разом із картинкою."));
        ImGui::PopTextWrapPos();
        Picture("shift_filter", shift_filter_texture_, ic::Image{}, 60.0f);
        ImGui::SameLine(0.0f, 16.0f);
        Picture("shift_map_base", shift_map_base_texture_, ic::Image{}, kSide * 0.75f);
        ImGui::SameLine(0.0f, 10.0f);
        Picture("shift_map_moved", shift_map_moved_texture_, ic::Image{}, kSide * 0.75f);
        ImGui::TextDisabled("%s", L("filter        before              after the move", "фільтр        до                  після зсуву"));
        Meter("shift_cnn_meter", shift_cnn_similarity_, "0%",
              Format(L("maps alike, moved back: %.0f%%", "карти збігаються, зсунуті назад: %.0f%%"), shift_cnn_similarity_ * 100.0f).c_str(),
              kCnnColour, std::min(ImGui::GetContentRegionAvail().x - 10.0f, 320.0f));
        ImGui::EndTable();
    }

    // What it does to the answer.
    Section(L("How sure each network stays as the picture moves", "Наскільки кожна мережа впевнена, коли картинка зсувається"));
    const bool same_class = shift_class_mlp_ == shift_class_cnn_;
    ImGui::PushTextWrapPos(0.0f);
    if (same_class) {
        ImGui::TextUnformatted(Format(L("The probability each network gives to %s, for every shift right or left (the yellow line "
                                        "is the shift chosen above).",
                                        "Ймовірність, яку кожна мережа дає класу %s, для кожного зсуву вправо чи вліво (жовта лінія - "
                                        "зсув, обраний вище)."),
                                      ClassName(shift_class_mlp_))
                                   .c_str());
    } else {
        ImGui::TextUnformatted(L("The probability each network gives to its own answer on the unmoved picture, for every shift "
                                 "right or left (the yellow line is the shift chosen above).",
                                 "Ймовірність, яку кожна мережа дає своїй відповіді на незсунутій картинці, для кожного зсуву "
                                 "вправо чи вліво (жовта лінія - зсув, обраний вище)."));
    }
    ImGui::PopTextWrapPos();
    DrawShiftCurves(std::min(ImGui::GetContentRegionAvail().x - 10.0f, 640.0f), 150.0f);
    ImGui::TextColored(kMlpColour, "MLP");
    ImGui::SameLine();
    ImGui::TextColored(kCnnColour, "CNN");

    // The measured outcome, in words: how far each holds above one half.
    const auto held = [&](const std::vector<float>& curve) {
        int from = reach;
        int to = reach;
        while (from > 0 && curve[static_cast<std::size_t>(from - 1)] >= 0.5f) {
            --from;
        }
        while (to + 1 < static_cast<int>(curve.size()) && curve[static_cast<std::size_t>(to + 1)] >= 0.5f) {
            ++to;
        }
        return curve[static_cast<std::size_t>(reach)] >= 0.5f ? std::pair{from - reach, to - reach} : std::pair{1, 0};
    };
    const auto [mlp_from, mlp_to] = held(shift_curve_mlp_);
    const auto [cnn_from, cnn_to] = held(shift_curve_cnn_);
    const auto range = [&](int from, int to) {
        return from > to ? std::string(L("not even unmoved", "навіть без зсуву ні"))
                         : Format(L("from %+d to %+d dots", "від %+d до %+d крапок"), from, to);
    };
    WordFormula({{L("Holds to its answer (over 50%): ", "Тримається відповіді (понад 50%): "), TextColour()},
                 {"MLP ", kMlpColour},
                 {range(mlp_from, mlp_to), kMlpColour},
                 {",  ", TextColour()},
                 {"CNN ", kCnnColour},
                 {range(cnn_from, cnn_to), kCnnColour}});
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", L("A CNN is also made to forgive small shifts by its pooling (each 2x2 square keeps only its largest "
                                "value), so a stroke moved by a dot or two often lands in the same square. Moved far enough, "
                                "both networks lose the picture: neither saw pictures that far off-centre while learning.",
                                "CNN ще й навмисно прощає малі зсуви завдяки зменшенню (з кожного квадрата 2x2 лишається тільки "
                                "найбільше значення), тож риска, зсунута на крапку-дві, часто потрапляє в той самий квадрат. "
                                "Якщо зсунути досить далеко, губляться обидві мережі: так далеко від центру картинок вони під "
                                "час навчання не бачили."));
    ImGui::PopTextWrapPos();

    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled(L("Both trained on the same %zu pictures of the open dataset; on the fifth they did not learn from: MLP %.1f%%, CNN %.1f%%.",
                          "Обидві навчено на тих самих %zu картинках відкритого набору; на п'ятій частині, якої вони не бачили: MLP %.1f%%, CNN %.1f%%."),
                        comparison_.Images(), comparison_.Mlp().evaluation.accuracy * 100.0f, comparison_.Cnn().evaluation.accuracy * 100.0f);
    ImGui::PopTextWrapPos();
    if (shift_seen_) {
        ImGui::TextColored(kWarn, "%s", L("This picture was one of their training pictures.", "Ця картинка була серед їхніх навчальних."));
    }
    if (ImGui::SmallButton(L("Train them again", "Навчити їх наново"))) {
        comparison_.Start(dataset, dataset_.Spec(), training_.Spec().thread_count);
    }
}

}  // namespace gui
