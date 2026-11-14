// The networks step by step: the MLP's layers, one neuron and one output worked out by
// hand; the CNN's filters, maps, pooling, second layer and decision, each picked with the
// mouse and worked out by hand; the answer; and a real training step on this image.
#include "explain_panel.h"

#include "explain_widgets.h"
#include "help.h"

#include "ic/mlp.h"
#include "ic/softmax.h"
#include "ic/visualise.h"

#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>

namespace gui {
namespace {

using namespace widgets;

const ic::Text kMlpShapeText = {
    "An MLP (multi-layer perceptron) is a few layers of \"neurons\". A neuron here is nothing alive: "
    "it is a small formula. It takes numbers, multiplies each by its own weight, adds everything up, "
    "and passes the result through a switch that lets only useful signals on. The first layer takes "
    "the numbers of the image, the next one takes the answers of the first, and so on. The last layer "
    "has one neuron per class, and its answer is the class's score. Brighter circles below fired "
    "more for this image; the lines are the strongest weights, red plus and blue minus.",
    "MLP (багатошаровий перцептрон) - це кілька шарів «нейронів». Нейрон тут - нічого живого, це "
    "маленька формула. Він бере числа, множить кожне на свою вагу, усе додає і пропускає результат "
    "через «вимикач», який пропускає далі лише корисні сигнали. Перший шар бере числа зображення, "
    "наступний - відповіді першого, і так далі. Останній шар має по нейрону на клас, і його відповідь "
    "- бал класу. Нижче яскравіші кола сильніше спрацювали на цьому зображенні; лінії - найсильніші "
    "ваги, червоні плюс, сині мінус."};
const ic::Text kMlpNeuronText = {
    "One neuron of the first layer, worked out on this image. Each neuron learned its own weights, "
    "one per number of the image: as a picture they show the pattern the neuron looks for. The "
    "neuron multiplies every number of the image by its weight, adds it all up with its bias, and "
    "then the switch (activation) decides how strongly it fires. Pick another neuron below.",
    "Один нейрон першого шару, порахований на цьому зображенні. Кожен нейрон вивчив свої ваги, по "
    "одній на кожне число зображення: картинкою вони показують шаблон, який нейрон шукає. Нейрон "
    "множить кожне число зображення на його вагу, додає все разом зі своїм зсувом, а потім "
    "«вимикач» (активація) вирішує, наскільки сильно нейрон спрацює. Нижче можна обрати інший нейрон."};
const ic::Text kMlpOutputText = {
    "The output layer has one neuron per class, and each works exactly like the neuron of the "
    "previous step, only its inputs are not pixels but the answers of the hidden neurons. Its sum is "
    "the class's score z. A hidden neuron that fired strongly and has a large weight to a class "
    "pushes that class up.",
    "Вихідний шар має по нейрону на клас, і кожен працює точно як нейрон із попереднього кроку, лише "
    "на вході в нього не пікселі, а відповіді прихованих нейронів. Його сума - бал класу z. "
    "Прихований нейрон, що сильно спрацював і має велику вагу до класу, підштовхує цей клас угору."};
const ic::Text kProbabilitiesText = {
    "The scores become probabilities in the same way as in softmax regression: e to the power of "
    "each score, divided by the sum of them all.",
    "Бали стають ймовірностями так само, як у softmax-регресії: e в степені кожного бала, поділене на "
    "суму всіх."};
const ic::Text kCnnShapeText = {
    "A CNN (convolutional network) is not given ready-made features: it learns by itself what to look "
    "at. First small 3x3 \"filters\" slide over the image and look for simple strokes. Then the maps "
    "are made smaller. A second layer of filters looks for combinations of strokes: corners, curves, "
    "loops. At the end, ordinary neurons, as in an MLP, make the decision. Every weight of every "
    "filter was learned during training.",
    "CNN (згорткова мережа) не отримує готових ознак: вона сама вчиться, на що дивитися. Спершу малі "
    "«фільтри» 3x3 ковзають по зображенню й шукають прості штрихи. Потім карти зменшуються. Другий шар "
    "фільтрів шукає поєднання штрихів: кути, вигини, петлі. Наприкінці звичайні нейрони, як у MLP, "
    "ухвалюють рішення. Кожну вагу кожного фільтра вивчено під час навчання."};
const ic::Text kCnnFilterText = {
    "A filter is a small 3x3 square of learned weights. It is laid over the image at one place: each "
    "of the 9 pixels under it is multiplied by the weight above it, the 9 products are added up with "
    "the filter's bias, and a negative result becomes 0. The result is one point of the filter's map. "
    "Then the filter moves one pixel on and does the same, at every place of the image. Click a map "
    "to pick a filter, click the image to pick a place.",
    "Фільтр - це маленький квадрат 3x3 із вивчених ваг. Його кладуть на зображення в одному місці: "
    "кожен із 9 пікселів під ним множиться на вагу над ним, 9 добутків додаються разом зі зсувом "
    "фільтра, а від'ємний результат стає 0. Результат - одна точка карти фільтра. Потім фільтр "
    "зсувається на піксель і робить те саме, у кожному місці зображення. Клацніть карту, щоб обрати "
    "фільтр, клацніть зображення, щоб обрати місце."};
const ic::Text kCnnFirstMapsText = {
    "Each filter has gone over the whole image and drawn a map: bright where its pattern was found, "
    "dark where not. Some filters find edges of one direction, some the stroke itself, some the "
    "background. The small square above each map is the filter itself. Click one to work it out on "
    "step 2.",
    "Кожен фільтр пройшов по всьому зображенню й намалював карту: світле там, де його шаблон знайшовся, "
    "темне - де ні. Одні фільтри знаходять краї певного напрямку, інші - сам штрих, ще інші - тло. "
    "Маленький квадрат над кожною картою - сам фільтр. Клацніть один, щоб порахувати його на кроці 2."};
const ic::Text kCnnPoolingText = {
    "Pooling makes each map half as wide and half as high. The map is cut into 2x2 squares, and of "
    "each square only the largest of its 4 numbers is kept. The strongest finds survive, there are 4 "
    "times fewer numbers to work with, and a stroke shifted by a pixel gives almost the same result. "
    "Click the map to pick a square.",
    "Зменшення (pooling) робить кожну карту вдвічі вужчою й удвічі нижчою. Карту ділять на квадрати "
    "2x2, і з кожного квадрата лишають тільки найбільше з його 4 чисел. Найсильніші знахідки "
    "зберігаються, чисел стає вчетверо менше, а риска, зсунута на піксель, дає майже той самий "
    "результат. Клацніть карту, щоб обрати квадрат."};
const ic::Text kCnnSecondText = {
    "The second layer works like the first, with one difference: each of its filters looks at all the "
    "maps of the first layer at once, through a 3x3 window on each, and adds up everything it sees. "
    "So it can notice where several simple strokes meet: a corner, a curve, a loop. Below, one place "
    "of one second-layer map, taken apart into what each first-layer map contributed. Click a map to "
    "pick another.",
    "Другий шар працює як перший, з однією відмінністю: кожен його фільтр дивиться одразу на всі карти "
    "першого шару, крізь вікно 3x3 на кожній, і додає все, що бачить. Тож він може помітити, де "
    "сходяться кілька простих штрихів: кут, вигин, петлю. Нижче одне місце однієї карти другого шару, "
    "розкладене на те, що внесла кожна карта першого шару. Клацніть карту, щоб обрати іншу."};
const ic::Text kCnnDenseText = {
    "The last, smallest maps are laid out in one long row of numbers. From here on the network works "
    "like an MLP: neurons multiply these numbers by their weights and add them up, and at the end one "
    "neuron per class gives the class's score.",
    "Останні, найменші карти викладають в один довгий ряд чисел. Далі мережа працює як MLP: нейрони "
    "множать ці числа на свої ваги й додають, а наприкінці по одному нейрону на клас дають бал класу."};
const ic::Text kAnswerText = {
    "Everything above ends here: the class with the highest score is the answer.",
    "Усе, що вище, закінчується тут: клас із найбільшим балом - відповідь."};
const ic::Text kBackpropText = {
    "How the model learns, shown on this image. The model gives probabilities; we tell it which class "
    "was right (the target). From the difference it works out, for every weight, which way to move it "
    "so the right class gets more probability, and moves every weight a small step that way. That is "
    "all training is: this step, repeated over thousands of images. It runs on a copy, so the model on "
    "screen does not change. Press \"One step\".",
    "Як модель навчається, на цьому зображенні. Модель дає ймовірності; ми кажемо їй, який клас був "
    "правильним (ціль). З різниці вона обчислює для кожної ваги, куди її зсунути, щоб правильний клас "
    "отримав більшу ймовірність, і зсуває кожну вагу на малий крок у той бік. Усе навчання - це саме "
    "цей крок, повторений на тисячах зображень. Він виконується на копії, тож модель на екрані не "
    "змінюється. Натисніть «Один крок»."};

constexpr std::size_t kShownNeurons = 16;
constexpr std::size_t kListed = 8;
const ImU32 kPicked = IM_COL32(255, 210, 60, 255);

// The indices of a layer that are drawn: all of them when few, otherwise the most
// active, in their own order so the picture does not reshuffle.
std::vector<std::size_t> ShownNeurons(const std::vector<float>& values) {
    std::vector<std::size_t> order(values.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (order.size() > kShownNeurons) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kShownNeurons), order.end(),
                          [&](std::size_t a, std::size_t b) { return values[a] > values[b]; });
        order.resize(kShownNeurons);
        std::sort(order.begin(), order.end());
    }
    return order;
}

std::size_t Plane3(int channel, int y, int x, int size) {
    return (static_cast<std::size_t>(channel) * static_cast<std::size_t>(size) + static_cast<std::size_t>(y)) *
               static_cast<std::size_t>(size) +
           static_cast<std::size_t>(x);
}

void Frame(const ImVec4& box, ImU32 colour) {
    ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x - 2.0f, box.y - 2.0f), ImVec2(box.x + box.z + 2.0f, box.y + box.w + 2.0f), colour,
                                        0.0f, 0, 2.5f);
}

std::vector<float> DenseScores(const std::vector<float>& weights, const std::vector<float>& bias, std::size_t inputs,
                               const std::vector<float>& values) {
    std::vector<float> scores(bias.size(), 0.0f);
    for (std::size_t o = 0; o < bias.size(); ++o) {
        float sum = bias[o];
        for (std::size_t i = 0; i < inputs && i < values.size(); ++i) {
            sum += weights[o * inputs + i] * values[i];
        }
        scores[o] = sum;
    }
    return scores;
}

// A neuron's sum b + w1·x1 + ... + wN·xN: its largest terms as a table, then the total.
// Returns the total.
double TermsTable(const char* id, const float* weights, const std::vector<float>& inputs, float bias,
                  const std::function<std::string(std::size_t)>& name, const char* x_title) {
    std::vector<float> terms(inputs.size());
    double sum = bias;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        terms[i] = weights[i] * inputs[i];
        sum += terms[i];
    }
    if (ImGui::BeginTable(id, 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("input", "вхід"));
        ImGui::TableSetupColumn(x_title);
        ImGui::TableSetupColumn(L("weight", "вага"));
        ImGui::TableSetupColumn(L("product", "добуток"));
        ImGui::TableHeadersRow();
        for (std::size_t i : Strongest(terms, kListed)) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(name(i).c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%.3f", inputs[i]);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%+.3f", weights[i]);
            ImGui::TableSetColumnIndex(3);
            ImGui::TextColored(terms[i] >= 0.0f ? kGood : kBad, "%+.3f", terms[i]);
        }
        ImGui::EndTable();
    }
    double plus = 0.0;
    double minus = 0.0;
    for (float term : terms) {
        (term >= 0.0f ? plus : minus) += term;
    }
    ImGui::Text(L("all %zu products: pluses %+.3f, minuses %+.3f;  bias b = %+.3f", "усі %zu добутків: плюси %+.3f, мінуси %+.3f;  зсув b = %+.3f"),
                inputs.size(), plus, minus, bias);
    Big(Format("z = %+.3f %+.3f %+.3f = %+.3f", plus, minus, bias, sum).c_str(), kAccent);
    return sum;
}

std::string ActivationFormula(ic::Activation activation) {
    return activation == ic::Activation::kTanh ? "tanh(z) = (e^z − e^−z) / (e^z + e^−z)" : "ReLU(z) = max(0, z)";
}

float Activate(ic::Activation activation, float z) {
    return activation == ic::Activation::kTanh ? std::tanh(z) : std::max(0.0f, z);
}

// The core names its layers in English; in Ukrainian the words are swapped.
std::string LocalLayerName(std::string name) {
    if (HelpLanguage() != ic::Language::kUkrainian) {
        return name;
    }
    const std::pair<const char*, const char*> words[] = {
        {"output: one weight per feature and class", "вихід: по вазі на кожне число й клас"},
        {"output: ", "вихід: "},
        {"hidden: ", "прихований: "},
        {"hidden ", "прихований "},
        {"convolution ", "згортка "},
        {" classes", " класів"},
        {" neurons", " нейронів"},
        {" filters ", " фільтрів "}};
    for (const auto& [from, to] : words) {
        const std::size_t at = name.find(from);
        if (at != std::string::npos) {
            name.replace(at, std::string(from).size(), to);
        }
    }
    return name;
}

}  // namespace

void ExplainPanel::BuildNetwork() {
    mlp_trace_.clear();
    mlp_logits_.clear();
    mlp_top_neurons_.clear();
    mlp_neuron_textures_.clear();
    cnn_trace_ = {};
    cnn_logits_.clear();
    filter_textures_.clear();
    first_map_textures_.clear();
    pool_map_textures_.clear();
    second_map_textures_.clear();
    ResetSteps();
    target_ = true_label_ >= 0 ? true_label_ : prediction_.label;
    if (!has_prediction_ || features_.empty()) {
        return;
    }
    network_class_ = prediction_.label;

    const ic::Classifier* model = active_.Model().get();
    if (const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(model)) {
        const auto& layers = mlp->Layers();
        if (layers.empty() || layers.front().inputs != features_.size()) {
            return;
        }
        mlp_trace_ = mlp->Trace(features_.data());
        // The output layer's sums before softmax, worked out from the last hidden values.
        const ic::MlpClassifier::Layer& output = layers.back();
        mlp_logits_ = DenseScores(output.weights, output.bias, output.inputs, mlp_trace_[layers.size() - 1]);
        if (mlp_trace_.size() < 3) {
            return;
        }
        const std::vector<float>& hidden = mlp_trace_[1];
        std::vector<std::size_t> order(hidden.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        const std::size_t count = std::min<std::size_t>(kListed, order.size());
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count), order.end(),
                          [&](std::size_t a, std::size_t b) { return hidden[a] > hidden[b]; });
        mlp_top_neurons_.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count));
        mlp_neuron_ = mlp_top_neurons_.front();
        // One picture per first-layer neuron, of what it looks for: raw pixels only.
        if (kind_ == ic::FeatureKind::kRawPixels && layers.front().outputs <= 512) {
            const ic::MlpClassifier::Layer& first = layers.front();
            for (std::size_t neuron = 0; neuron < first.outputs; ++neuron) {
                const auto begin = first.weights.begin() + static_cast<std::ptrdiff_t>(neuron * first.inputs);
                auto texture = std::make_unique<Texture>();
                texture->Upload(ic::WeightsToHeatmap(VisibleWeights(std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(first.inputs))),
                                                     spec_.size, spec_.Channels()));
                mlp_neuron_textures_.push_back(std::move(texture));
            }
        }
        BuildTrainingRows();
    } else if (const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(model)) {
        const ic::CnnClassifier::ConvLayer& first = cnn->First();
        const std::size_t expected = static_cast<std::size_t>(cnn->Params().input_channels) *
                                     static_cast<std::size_t>(cnn->Params().input_size) *
                                     static_cast<std::size_t>(cnn->Params().input_size);
        if (features_.size() != expected) {
            return;
        }
        cnn_trace_ = cnn->TraceForward(features_.data());
        const std::vector<float>& read_out = cnn_trace_.hidden.empty() ? cnn_trace_.pool_second : cnn_trace_.hidden;
        cnn_logits_ = DenseScores(cnn->Dense().weights, cnn->Dense().bias, cnn->Dense().inputs, read_out);

        const std::size_t filter_size = static_cast<std::size_t>(first.in_channels) * static_cast<std::size_t>(first.kernel) *
                                        static_cast<std::size_t>(first.kernel);
        const auto plane = static_cast<std::size_t>(cnn_trace_.size) * static_cast<std::size_t>(cnn_trace_.size);
        const auto half_plane = static_cast<std::size_t>(cnn_trace_.half) * static_cast<std::size_t>(cnn_trace_.half);
        for (int f = 0; f < first.filters; ++f) {
            const auto index = static_cast<std::size_t>(f);
            auto filter = std::make_unique<Texture>();
            filter->Upload(ic::FilterToImage(first.weights.data() + index * filter_size, first.in_channels, first.kernel));
            filter_textures_.push_back(std::move(filter));
            auto map = std::make_unique<Texture>();
            map->Upload(ic::PlaneToImage(cnn_trace_.conv_first.data() + index * plane, cnn_trace_.size));
            first_map_textures_.push_back(std::move(map));
            auto pooled = std::make_unique<Texture>();
            pooled->Upload(ic::PlaneToImage(cnn_trace_.pool_first.data() + index * half_plane, cnn_trace_.half));
            pool_map_textures_.push_back(std::move(pooled));
        }
        for (int f = 0; f < cnn->Second().filters; ++f) {
            auto map = std::make_unique<Texture>();
            map->Upload(ic::PlaneToImage(cnn_trace_.conv_second.data() + static_cast<std::size_t>(f) * half_plane, cnn_trace_.half));
            second_map_textures_.push_back(std::move(map));
        }
        // The worked examples start where the network answered most strongly.
        float strongest = -1.0f;
        for (int f = 0; f < first.filters; ++f) {
            for (int y = 0; y < cnn_trace_.size; ++y) {
                for (int x = 0; x < cnn_trace_.size; ++x) {
                    const float value = cnn_trace_.conv_first[Plane3(f, y, x, cnn_trace_.size)];
                    if (value > strongest) {
                        strongest = value;
                        example_filter_ = f;
                        example_x_ = x;
                        example_y_ = y;
                    }
                }
            }
        }
        pool_x_ = example_x_ / 2;
        pool_y_ = example_y_ / 2;
        strongest = -1.0f;
        for (int f = 0; f < cnn->Second().filters; ++f) {
            for (int y = 0; y < cnn_trace_.half; ++y) {
                for (int x = 0; x < cnn_trace_.half; ++x) {
                    const float value = cnn_trace_.conv_second[Plane3(f, y, x, cnn_trace_.half)];
                    if (value > strongest) {
                        strongest = value;
                        second_filter_ = f;
                        second_x_ = x;
                        second_y_ = y;
                    }
                }
            }
        }
    }
}

void ExplainPanel::ScoreTable(const char* id, const std::vector<float>& scores) {
    if (scores.empty()) {
        return;
    }
    std::vector<std::size_t> order(scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
    const float top = scores[order.front()];
    const float bottom = scores[order.back()];
    if (!ImGui::BeginTable(id, 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    ImGui::TableSetupColumn(L("class", "клас"), ImGuiTableColumnFlags_WidthFixed, 130.0f);
    ImGui::TableSetupColumn("z", ImGuiTableColumnFlags_WidthFixed, 70.0f);
    ImGui::TableSetupColumn("bar", ImGuiTableColumnFlags_WidthFixed, 200.0f);
    for (std::size_t c : order) {
        const bool answer = static_cast<int>(c) == prediction_.label;
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(answer ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s%s", ClassName(static_cast<int>(c)),
                           static_cast<int>(c) == true_label_ ? L("  (right)", "  (правильний)") : "");
        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%+.3f", scores[c]);
        ImGui::TableSetColumnIndex(2);
        if (answer) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, kGood);
        }
        ImGui::ProgressBar(top > bottom ? (scores[c] - bottom) / (top - bottom) : 1.0f, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.7f), "");
        if (answer) {
            ImGui::PopStyleColor();
        }
    }
    ImGui::EndTable();
}

// --- MLP -------------------------------------------------------------------------------

void ExplainPanel::PageMlpShape() {
    Plain(kMlpShapeText);
    DrawMlpTable();
    DrawMlpDiagram();
}

void ExplainPanel::DrawMlpTable() {
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(active_.Model().get());
    if (mlp == nullptr) {
        return;
    }
    const auto& layers = mlp->Layers();
    if (mlp_trace_.size() != layers.size() + 1) {
        return;
    }
    Section(L("The layers", "Шари"));
    std::size_t parameters = 0;
    if (ImGui::BeginTable("mlp_layers", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(L("layer", "шар"));
        ImGui::TableSetupColumn(L("takes", "бере"));
        ImGui::TableSetupColumn(L("gives", "дає"));
        ImGui::TableSetupColumn(L("learned numbers", "вивчених чисел"));
        ImGui::TableHeadersRow();
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(kAccent, "%s", L("input", "вхід"));
        ImGui::TableSetColumnIndex(2);
        ImGui::Text(L("%zu numbers of the image", "%zu чисел зображення"), layers.front().inputs);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const bool output = i + 1 == layers.size();
            const std::size_t learned = layers[i].weights.size() + layers[i].bias.size();
            parameters += learned;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(output ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s",
                               output ? L("output", "вихідний") : Format(L("hidden %zu", "прихований %zu"), i + 1).c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::Text(L("%zu numbers", "%zu чисел"), layers[i].inputs);
            ImGui::TableSetColumnIndex(2);
            if (output) {
                ImGui::Text(L("%zu scores, one per class", "%zu балів, по одному на клас"), layers[i].outputs);
            } else {
                ImGui::Text(L("%zu neurons (%s)", "%zu нейронів (%s)"), layers[i].outputs, ic::ActivationName(mlp->Params().activation));
            }
            ImGui::TableSetColumnIndex(3);
            ImGui::Text(L("%zu x %zu weights + %zu biases = %zu", "%zu x %zu ваг + %zu зсувів = %zu"), layers[i].outputs, layers[i].inputs,
                        layers[i].bias.size(), learned);
        }
        ImGui::EndTable();
    }
    ImGui::Text(L("In all, %zu numbers were learned in training.", "Усього під час навчання вивчено %zu чисел."), parameters);

}

void ExplainPanel::DrawMlpDiagram() {
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(active_.Model().get());
    if (mlp == nullptr) {
        return;
    }
    const auto& layers = mlp->Layers();
    if (mlp_trace_.size() != layers.size() + 1) {
        return;
    }
    Section(L("The network at work on this image", "Мережа в роботі на цьому зображенні"));
    const float width = std::max(360.0f, ImGui::GetContentRegionAvail().x - 8.0f);
    const float height = 320.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("mlp_diagram", ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* draw = ImGui::GetWindowDrawList();

    const float image_side = 100.0f;
    const float left = origin.x + image_side + 40.0f;
    const float right = origin.x + width - 130.0f;
    const float top = origin.y + 14.0f;
    const float bottom = origin.y + height - 34.0f;
    if (prepared_texture_.Valid()) {
        const float y = origin.y + (height - image_side) * 0.5f;
        draw->AddImage(static_cast<ImTextureID>(prepared_texture_.Id()), ImVec2(origin.x, y), ImVec2(origin.x + image_side, y + image_side));
    }
    char label[256];
    std::snprintf(label, sizeof(label), L("%zu inputs", "%zu входів"), layers.front().inputs);
    draw->AddText(ImVec2(origin.x, bottom + 8.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);

    const std::size_t columns = layers.size();
    std::vector<std::vector<std::size_t>> shown(columns);
    std::vector<std::vector<ImVec2>> places(columns);
    for (std::size_t c = 0; c < columns; ++c) {
        shown[c] = ShownNeurons(mlp_trace_[c + 1]);
        const float x = columns == 1 ? right : left + (right - left) * static_cast<float>(c) / static_cast<float>(columns - 1);
        for (std::size_t n = 0; n < shown[c].size(); ++n) {
            places[c].push_back(ImVec2(x, top + (bottom - top) * (static_cast<float>(n) + 0.5f) / static_cast<float>(shown[c].size())));
        }
    }
    for (const ImVec2& to : places.front()) {
        draw->AddLine(ImVec2(origin.x + image_side + 2.0f, origin.y + height * 0.5f), to, IM_COL32(150, 160, 190, 40));
    }
    for (std::size_t c = 1; c < columns; ++c) {
        const ic::MlpClassifier::Layer& layer = layers[c];
        float largest = 0.0f;
        for (std::size_t o : shown[c]) {
            for (std::size_t i : shown[c - 1]) {
                largest = std::max(largest, std::abs(layer.weights[o * layer.inputs + i]));
            }
        }
        for (std::size_t a = 0; a < shown[c].size(); ++a) {
            for (std::size_t b = 0; b < shown[c - 1].size(); ++b) {
                const float weight = layer.weights[shown[c][a] * layer.inputs + shown[c - 1][b]];
                const float share = largest > 0.0f ? std::abs(weight) / largest : 0.0f;
                if (share < 0.2f) {
                    continue;
                }
                const ImVec4 colour = weight >= 0.0f ? ImVec4(0.94f, 0.42f, 0.35f, 0.6f * share) : ImVec4(0.35f, 0.55f, 0.98f, 0.6f * share);
                draw->AddLine(places[c - 1][b], places[c][a], ImGui::GetColorU32(colour), 1.0f);
            }
        }
    }
    const float radius = std::clamp((bottom - top) / static_cast<float>(kShownNeurons) * 0.38f, 3.0f, 8.0f);
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    for (std::size_t c = 0; c < columns; ++c) {
        const std::vector<float>& values = mlp_trace_[c + 1];
        const float largest = std::max(1e-6f, *std::max_element(values.begin(), values.end()));
        const bool output = c + 1 == columns;
        for (std::size_t n = 0; n < shown[c].size(); ++n) {
            const std::size_t neuron = shown[c][n];
            const float share = std::clamp(values[neuron] / largest, 0.0f, 1.0f);
            const ImVec2 at = places[c][n];
            draw->AddCircleFilled(at, radius, ImGui::GetColorU32(ImVec4(0.15f + 0.8f * share, 0.2f + 0.7f * share, 0.3f + 0.45f * share, 1.0f)));
            draw->AddCircle(at, radius, IM_COL32(200, 210, 230, 120));
            if (output) {
                std::snprintf(label, sizeof(label), "%s %.0f%%", ClassName(static_cast<int>(neuron)), values[neuron] * 100.0f);
                draw->AddText(ImVec2(at.x + radius + 4.0f, at.y - 7.0f),
                              static_cast<int>(neuron) == prediction_.label ? ImGui::GetColorU32(kGood) : ImGui::GetColorU32(ImGuiCol_TextDisabled),
                              label);
            }
            if (hovered && std::abs(mouse.x - at.x) <= radius + 2.0f && std::abs(mouse.y - at.y) <= radius + 2.0f) {
                if (output) {
                    ImGui::SetTooltip(L("%s: probability %.4f", "%s: ймовірність %.4f"), ClassName(static_cast<int>(neuron)), values[neuron]);
                } else {
                    ImGui::SetTooltip(L("hidden layer %zu, neuron %zu: %.4f", "прихований шар %zu, нейрон %zu: %.4f"), c + 1, neuron + 1, values[neuron]);
                }
            }
        }
        const float x = places[c].empty() ? left : places[c].front().x;
        if (output) {
            std::snprintf(label, sizeof(label), L("%zu classes", "%zu класів"), values.size());
        } else if (values.size() > shown[c].size()) {
            std::snprintf(label, sizeof(label), L("16 most active of %zu", "16 найактивніших із %zu"), values.size());
        } else {
            std::snprintf(label, sizeof(label), L("%zu neurons", "%zu нейронів"), values.size());
        }
        draw->AddText(ImVec2(x - 30.0f, bottom + 8.0f), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
    }
}

void ExplainPanel::PageMlpNeuron() {
    Plain(kMlpNeuronText);
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(active_.Model().get());
    if (mlp_top_neurons_.empty() || mlp_trace_.size() < 3) {
        return;
    }
    const ic::MlpClassifier::Layer& first = mlp->Layers().front();
    const ic::Activation activation = mlp->Params().activation;
    mlp_neuron_ = std::min(mlp_neuron_, first.outputs - 1);

    Section(L("Pick a neuron (the 8 that fired most for this image)", "Оберіть нейрон (8 найактивніших на цьому зображенні)"));
    for (std::size_t i = 0; i < mlp_top_neurons_.size(); ++i) {
        const std::size_t neuron = mlp_top_neurons_[i];
        if (i > 0) {
            NextInRow(mlp_neuron_textures_.empty() ? 110.0f : 64.0f);
        }
        ImGui::PushID(static_cast<int>(neuron));
        if (!mlp_neuron_textures_.empty()) {
            ImGui::BeginGroup();
            const ImVec4 box = Picture("neuron", *mlp_neuron_textures_[neuron], ic::Image{}, 64.0f);
            if (ImGui::IsItemClicked()) {
                mlp_neuron_ = neuron;
            }
            if (neuron == mlp_neuron_) {
                Frame(box, kPicked);
            }
            ImGui::TextDisabled("#%zu: %.2f", neuron + 1, mlp_trace_[1][neuron]);
            ImGui::EndGroup();
        } else if (ImGui::Selectable(Format(L("neuron %zu: %.2f", "нейрон %zu: %.2f"), neuron + 1, mlp_trace_[1][neuron]).c_str(),
                                     neuron == mlp_neuron_, 0, ImVec2(110.0f, 0.0f))) {
            mlp_neuron_ = neuron;
        }
        ImGui::PopID();
    }

    const std::size_t neuron = mlp_neuron_;
    const float* weights = first.weights.data() + neuron * first.inputs;
    if (!mlp_neuron_textures_.empty()) {
        Section(L("What this neuron looks for", "Що шукає цей нейрон"));
        constexpr float kSide = 140.0f;
        ImGui::BeginGroup();
        Picture("neuron_weights", *mlp_neuron_textures_[neuron], ic::Image{}, kSide);
        ImGui::TextDisabled(L("weights of neuron %zu", "ваги нейрона %zu"), neuron + 1);
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 16.0f);
        ImGui::BeginGroup();
        Picture("neuron_image", prepared_texture_, prepared_, kSide);
        ImGui::TextDisabled("%s", L("this image", "це зображення"));
        ImGui::EndGroup();
        ImGui::SameLine(0.0f, 16.0f);
        ImGui::BeginGroup();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(L("Red places add to the sum where the image is bright, blue ones take away. The neuron fires "
                                 "strongly when the image is bright where its weights are red.",
                                 "Червоні місця додають до суми там, де зображення світле, сині - віднімають. Нейрон "
                                 "спрацьовує сильно, коли зображення світле там, де його ваги червоні."));
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    }

    Section(L("Step 1: the sum", "Крок 1: сума"));
    Formula("z = b + w1 · x1 + w2 · x2 + ... + wN · xN");
    Symbols("neuron_symbols",
            {{"x1 ... xN", L("the numbers of the image", "числа зображення"), Format(L("N = %zu", "N = %zu"), first.inputs)},
             {"w1 ... wN", L("this neuron's weights, learned in training", "ваги цього нейрона, вивчені під час навчання"), ""},
             {"b", L("its bias, also learned", "його зсув, теж вивчений"), Format("%+.3f", first.bias[neuron])},
             {"z", L("the sum, before the switch", "сума, до «вимикача»"), ""}});
    const double z = TermsTable("neuron_terms", weights, features_, first.bias[neuron],
                                [&](std::size_t i) { return LocalFeature(kind_.value_or(ic::FeatureKind::kRawPixels), i, spec_); },
                                L("number x", "число x"));

    Section(L("Step 2: the switch (activation)", "Крок 2: «вимикач» (активація)"));
    Formula(ActivationFormula(activation).c_str());
    if (activation == ic::Activation::kRelu) {
        Note({"ReLU keeps a positive sum as it is and turns a negative one into 0: the neuron either fires, and how "
              "strongly, or stays silent.",
              "ReLU лишає додатну суму як є, а від'ємну перетворює на 0: нейрон або спрацьовує (і наскільки сильно), "
              "або мовчить."});
    } else {
        Note({"tanh squeezes any sum into the range from -1 to 1.", "tanh стискає будь-яку суму в межі від -1 до 1."});
    }
    const float fired = mlp_trace_[1][neuron];
    Big(Format("%s(%.3f) = %.3f", ic::ActivationName(activation), z, Activate(activation, static_cast<float>(z))).c_str(), kGood);
    const bool agrees = std::abs(Activate(activation, static_cast<float>(z)) - fired) < 1e-3f * (1.0f + std::abs(fired));
    Verdict(agrees, agrees ? L("The network itself gave this neuron the same value.", "Мережа сама дала цьому нейрону те саме значення.")
                           : L("The network gave this neuron a different value.", "Мережа дала цьому нейрону інше значення."));
    ImGui::Text(L("All %zu neurons of the layer do the same, each with its own weights.", "Усі %zu нейронів шару роблять те саме, кожен зі своїми вагами."),
                first.outputs);
}

void ExplainPanel::PageMlpOutput() {
    Plain(kMlpOutputText);
    const auto* mlp = dynamic_cast<const ic::MlpClassifier*>(active_.Model().get());
    const auto& layers = mlp->Layers();
    if (mlp_logits_.empty() || mlp_trace_.size() < 2) {
        return;
    }
    const ic::MlpClassifier::Layer& output = layers.back();
    const std::vector<float>& hidden = mlp_trace_[layers.size() - 1];
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(L("Class shown (* is the model's answer):", "Показаний клас (* - відповідь моделі):"));
    ClassButtons("mlp_class", active_.ClassNames(), &network_class_, prediction_.label);
    const auto c = static_cast<std::size_t>(std::clamp(network_class_, 0, static_cast<int>(output.outputs) - 1));

    Section(Format(L("The score of class %s", "Бал класу %s"), ClassName(static_cast<int>(c))).c_str());
    Formula("z = b + v1 · h1 + v2 · h2 + ... + vM · hM");
    Symbols("output_symbols",
            {{"h1 ... hM", L("the answers of the last hidden layer's neurons (what fired)", "відповіді нейронів останнього прихованого шару (що спрацювало)"),
              Format("M = %zu", hidden.size())},
             {"v1 ... vM", Format(L("the weights from each of them to class %s", "ваги від кожного з них до класу %s"), ClassName(static_cast<int>(c))),
              ""},
             {"b", L("the class's bias", "зсув класу"), Format("%+.3f", output.bias[c])}});
    const bool pictures = layers.size() == 2 && !mlp_neuron_textures_.empty();
    const double z = TermsTable("output_terms", output.weights.data() + c * output.inputs, hidden, output.bias[c],
                                [&](std::size_t i) { return Format(L("neuron %zu", "нейрон %zu"), i + 1); }, L("answer h", "відповідь h"));
    if (pictures) {
        // What the hidden neurons that pushed hardest for this class look for.
        std::vector<float> terms(hidden.size());
        for (std::size_t i = 0; i < hidden.size(); ++i) {
            terms[i] = output.weights[c * output.inputs + i] * hidden[i];
        }
        ImGui::TextDisabled("%s", L("The neurons that pushed this class up most, and what each looks for:",
                                    "Нейрони, що найбільше підняли цей клас, і що шукає кожен:"));
        std::vector<std::size_t> order(terms.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return terms[a] > terms[b]; });
        int shown = 0;
        for (std::size_t i : order) {
            if (terms[i] <= 0.0f || shown == 6) {
                break;
            }
            if (shown > 0) {
                NextInRow(64.0f);
            }
            ImGui::BeginGroup();
            ImGui::PushID(static_cast<int>(i));
            Picture("pushed", *mlp_neuron_textures_[i], ic::Image{}, 64.0f);
            ImGui::PopID();
            ImGui::TextDisabled("#%zu %+.2f", i + 1, terms[i]);
            ImGui::EndGroup();
            ++shown;
        }
    }
    const bool agrees = std::abs(static_cast<float>(z) - mlp_logits_[c]) < 1e-3f * (1.0f + std::abs(mlp_logits_[c]));
    Verdict(agrees, agrees ? L("The same score the network computed.", "Той самий бал, що порахувала мережа.")
                           : L("The network computed a different score.", "Мережа порахувала інший бал."));

    Section(L("Every class: the same sum with its own weights", "Кожен клас: та сама сума зі своїми вагами"));
    ScoreTable("mlp_scores", mlp_logits_);
}

void ExplainPanel::PageMlpProbabilities() {
    Plain(kProbabilitiesText);
    SoftmaxWorked(mlp_logits_, &prediction_.scores);
}

// --- CNN -------------------------------------------------------------------------------

void ExplainPanel::PageCnnShape() {
    Plain(kCnnShapeText);
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(active_.Model().get());
    if (cnn_trace_.output.empty()) {
        Note({"This image does not match the input the network was built for.", "Це зображення не відповідає входу, під який побудовано мережу."});
        return;
    }
    const ic::CnnClassifier::ConvLayer& first = cnn->First();
    const ic::CnnClassifier::ConvLayer& second = cnn->Second();
    Section(L("The layers, in order", "Шари, по черзі"));
    if (!ImGui::BeginTable("cnn_layers", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    ImGui::TableSetupColumn(L("step", "крок"));
    ImGui::TableSetupColumn(L("what it does", "що робить"));
    ImGui::TableSetupColumn(L("gives", "дає"));
    ImGui::TableSetupColumn(L("learned numbers", "вивчених чисел"));
    ImGui::TableHeadersRow();
    const auto row = [](const std::string& step, const std::string& what, const std::string& gives, const std::string& learned) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(kAccent, "%s", step.c_str());
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(what.c_str());
        ImGui::TableSetColumnIndex(2);
        ImGui::TextUnformatted(gives.c_str());
        ImGui::TableSetColumnIndex(3);
        ImGui::TextUnformatted(learned.c_str());
    };
    row(L("input", "вхід"), L("the image", "зображення"), Format(L("%d x %d pixels, %d channel(s)", "%d x %d пікселів, каналів: %d"), cnn_trace_.size, cnn_trace_.size, first.in_channels), "");
    row(L("convolution 1", "згортка 1"), Format(L("%d filters %dx%d look for simple strokes", "%d фільтрів %dx%d шукають прості штрихи"), first.filters, first.kernel, first.kernel),
        Format(L("%d maps %d x %d", "%d карт %d x %d"), first.filters, cnn_trace_.size, cnn_trace_.size), Format("%zu", first.weights.size() + first.bias.size()));
    row(L("pooling 1", "зменшення 1"), L("keeps the largest of every 2x2", "лишає найбільше з кожних 2x2"),
        Format(L("%d maps %d x %d", "%d карт %d x %d"), first.filters, cnn_trace_.half, cnn_trace_.half), "0");
    row(L("convolution 2", "згортка 2"), Format(L("%d filters look for combinations", "%d фільтрів шукають поєднання"), second.filters),
        Format(L("%d maps %d x %d", "%d карт %d x %d"), second.filters, cnn_trace_.half, cnn_trace_.half), Format("%zu", second.weights.size() + second.bias.size()));
    row(L("pooling 2", "зменшення 2"), L("keeps the largest of every 2x2", "лишає найбільше з кожних 2x2"),
        Format(L("%d maps %d x %d = %zu numbers", "%d карт %d x %d = %zu чисел"), second.filters, cnn_trace_.quarter, cnn_trace_.quarter, cnn_trace_.pool_second.size()), "0");
    if (!cnn->Hidden().weights.empty()) {
        row(L("dense", "повнозв'язний"), L("neurons, as in an MLP", "нейрони, як у MLP"), Format(L("%zu neurons", "%zu нейронів"), cnn->Hidden().outputs),
            Format("%zu", cnn->Hidden().weights.size() + cnn->Hidden().bias.size()));
    }
    row(L("output", "вихід"), L("one neuron per class, then softmax", "по нейрону на клас, потім softmax"),
        Format(L("%zu probabilities", "%zu ймовірностей"), cnn->Dense().outputs), Format("%zu", cnn->Dense().weights.size() + cnn->Dense().bias.size()));
    ImGui::EndTable();
}

void ExplainPanel::PageCnnFilter() {
    Plain(kCnnFilterText);
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(active_.Model().get());
    if (cnn_trace_.output.empty()) {
        return;
    }
    const ic::CnnClassifier::ConvLayer& first = cnn->First();
    const int k = first.kernel;
    const int pad = k / 2;
    const int size = cnn_trace_.size;

    Section(L("Pick a filter (its map below the small filter)", "Оберіть фільтр (його карта під маленьким фільтром)"));
    for (std::size_t f = 0; f < first_map_textures_.size(); ++f) {
        if (f > 0) {
            NextInRow(56.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(f));
        Picture("filter", *filter_textures_[f], ic::Image{}, 24.0f);
        const ImVec4 box = Picture("map", *first_map_textures_[f], ic::Image{}, 56.0f);
        if (ImGui::IsItemClicked()) {
            example_filter_ = static_cast<int>(f);
        }
        if (static_cast<int>(f) == example_filter_) {
            Frame(box, kPicked);
        }
        ImGui::PopID();
        ImGui::TextDisabled("%zu", f + 1);
        ImGui::EndGroup();
    }
    const int f = example_filter_;

    Section(Format(L("Filter %d at place %d, %d", "Фільтр %d у місці %d, %d"), f + 1, example_x_, example_y_).c_str());
    ImGui::BeginGroup();
    const ImVec4 box = Picture("filter_image", prepared_texture_, prepared_, 170.0f);
    const float pixel = box.z / static_cast<float>(std::max(1, size));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        example_x_ = std::clamp(static_cast<int>((mouse.x - box.x) / pixel), 0, size - 1);
        example_y_ = std::clamp(static_cast<int>((mouse.y - box.y) / pixel), 0, size - 1);
    }
    ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x + static_cast<float>(example_x_ - pad) * pixel, box.y + static_cast<float>(example_y_ - pad) * pixel),
                                        ImVec2(box.x + static_cast<float>(example_x_ - pad + k) * pixel, box.y + static_cast<float>(example_y_ - pad + k) * pixel),
                                        kPicked, 0.0f, 0, 2.0f);
    ImGui::TextDisabled("%s", L("click or drag: the window", "клацніть або тягніть: вікно"));
    ImGui::EndGroup();

    // Input, weights and products, summed over the input channels when there are several.
    std::vector<float> patch(static_cast<std::size_t>(k * k), 0.0f);
    std::vector<float> weights(static_cast<std::size_t>(k * k), 0.0f);
    std::vector<float> products(static_cast<std::size_t>(k * k), 0.0f);
    double sum = first.bias[static_cast<std::size_t>(f)];
    for (int c = 0; c < first.in_channels; ++c) {
        for (int ky = 0; ky < k; ++ky) {
            for (int kx = 0; kx < k; ++kx) {
                const int iy = example_y_ + ky - pad;
                const int ix = example_x_ + kx - pad;
                const float value = iy >= 0 && iy < size && ix >= 0 && ix < size ? cnn_trace_.input[Plane3(c, iy, ix, size)] : 0.0f;
                const float weight = first.weights[((static_cast<std::size_t>(f) * first.in_channels + c) * k + ky) * k + kx];
                const auto cell = static_cast<std::size_t>(ky * k + kx);
                patch[cell] += value;
                weights[cell] += weight;
                products[cell] += value * weight;
                sum += value * weight;
            }
        }
    }
    const float cell = 44.0f;
    const auto grid = [&](const char* id, const char* title, const std::vector<float>& values, float low, float high, bool signed_colours,
                          const char* format) {
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::BeginGroup();
        ImGui::TextUnformatted(title);
        NumberGrid(id, values.data(), k, k, cell, low, high, signed_colours, format);
        ImGui::EndGroup();
    };
    const auto sign = [&](const char* text) {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::BeginGroup();
        ImGui::Dummy(ImVec2(0.0f, cell * static_cast<float>(k) * 0.45f));
        Big(text, kAccent);
        ImGui::EndGroup();
    };
    grid("patch", L("pixels under the window", "пікселі під вікном"), patch, 0.0f, 1.0f, false, "%.2f");
    sign("x");
    const float wmax = std::max({*std::max_element(weights.begin(), weights.end()), -*std::min_element(weights.begin(), weights.end()), 1e-6f});
    grid("weights", Format(L("filter %d weights", "ваги фільтра %d"), f + 1).c_str(), weights, -wmax, wmax, true, "%+.2f");
    sign("=");
    const float pmax = std::max({*std::max_element(products.begin(), products.end()), -*std::min_element(products.begin(), products.end()), 1e-6f});
    grid("products", L("products", "добутки"), products, -pmax, pmax, true, "%+.2f");
    if (first.in_channels > 1) {
        Note({"Three colour channels: every cell adds up its red, green and blue parts.",
              "Три канали кольору: кожна клітинка складає свої червону, зелену й синю частини."});
    }

    Section(L("The formula", "Формула"));
    Formula(L("s = b + (pixel1 · w1 + ... + pixel9 · w9);   map point = max(0, s)",
              "s = b + (піксель1 · w1 + ... + піксель9 · w9);   точка карти = max(0, s)"));
    const float sum_products = std::accumulate(products.begin(), products.end(), 0.0f);
    Symbols("filter_symbols",
            {{L("pixel1 ... pixel9", "піксель1 ... піксель9"), L("the 9 pixels under the window (left grid)", "9 пікселів під вікном (ліва сітка)"), ""},
             {"w1 ... w9", L("the filter's weights (middle grid)", "ваги фільтра (середня сітка)"), ""},
             {"b", L("the filter's bias", "зсув фільтра"), Format("%+.3f", first.bias[static_cast<std::size_t>(f)])},
             {"s", L("the sum", "сума"), Format("%+.3f", sum)},
             {"max(0, s)", L("ReLU: a negative sum becomes 0", "ReLU: від'ємна сума стає 0"), Format("%.3f", std::max(0.0, sum))}});
    ImGui::Text(L("sum of the products = %+.3f;  s = %+.3f %+.3f = %+.3f", "сума добутків = %+.3f;  s = %+.3f %+.3f = %+.3f"), sum_products,
                first.bias[static_cast<std::size_t>(f)], sum_products, sum);
    Big(Format(L("map %d at %d, %d = max(0, %.3f) = %.3f", "карта %d у точці %d, %d = max(0, %.3f) = %.3f"), f + 1, example_x_, example_y_, sum,
               std::max(0.0, sum))
            .c_str(),
        kGood);
    const float stored = cnn_trace_.conv_first[Plane3(f, example_y_, example_x_, size)];
    const bool agrees = std::abs(stored - static_cast<float>(std::max(0.0, sum))) < 1e-3f * (1.0f + stored);
    Verdict(agrees, agrees ? L("The same value the network put on its map.", "Те саме значення, що мережа поставила на свою карту.")
                           : L("The network's map has a different value here.", "На карті мережі тут інше значення."));
    ImGui::Text(L("Repeated at %d x %d places for each of %d filters = %d such sums.", "Повторюється в %d x %d місцях для кожного з %d фільтрів = %d таких сум."),
                size, size, first.filters, size * size * first.filters);
}

void ExplainPanel::PageCnnFirstMaps() {
    Plain(kCnnFirstMapsText);
    if (cnn_trace_.output.empty()) {
        return;
    }
    Section(L("Every filter and its map", "Кожен фільтр і його карта"));
    ImGui::TextDisabled("%s", L("small square: the filter (red adds, blue subtracts); below: its map (bright: found)",
                                "малий квадрат - фільтр (червоне додає, синє віднімає); під ним - його карта (світле - знайдено)"));
    for (std::size_t f = 0; f < first_map_textures_.size(); ++f) {
        if (f > 0) {
            NextInRow(80.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(f));
        Picture("filter", *filter_textures_[f], ic::Image{}, 32.0f);
        const ImVec4 box = Picture("map", *first_map_textures_[f], ic::Image{}, 80.0f);
        if (ImGui::IsItemClicked()) {
            example_filter_ = static_cast<int>(f);
            page_ -= 1;  // to the worked filter
        }
        if (static_cast<int>(f) == example_filter_) {
            Frame(box, kPicked);
        }
        ImGui::PopID();
        ImGui::TextDisabled("%zu", f + 1);
        ImGui::EndGroup();
    }
}

void ExplainPanel::PageCnnPooling() {
    Plain(kCnnPoolingText);
    if (cnn_trace_.output.empty() || pool_map_textures_.empty()) {
        return;
    }
    const int f = example_filter_;
    const int size = cnn_trace_.size;
    Section(Format(L("Map %d of filter %d", "Карта %d фільтра %d"), f + 1, f + 1).c_str());
    ImGui::BeginGroup();
    const ImVec4 box = Picture("pool_before", *first_map_textures_[static_cast<std::size_t>(f)], ic::Image{}, 190.0f);
    const float pixel = box.z / static_cast<float>(std::max(1, size));
    if (ImGui::IsItemActive()) {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        pool_x_ = std::clamp(static_cast<int>((mouse.x - box.x) / pixel), 0, size - 1) / 2;
        pool_y_ = std::clamp(static_cast<int>((mouse.y - box.y) / pixel), 0, size - 1) / 2;
    }
    ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x + static_cast<float>(pool_x_ * 2) * pixel, box.y + static_cast<float>(pool_y_ * 2) * pixel),
                                        ImVec2(box.x + static_cast<float>(pool_x_ * 2 + 2) * pixel, box.y + static_cast<float>(pool_y_ * 2 + 2) * pixel),
                                        kPicked, 0.0f, 0, 2.0f);
    ImGui::TextDisabled(L("before: %d x %d", "до: %d x %d"), size, size);
    ImGui::EndGroup();
    std::vector<float> square(4);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int y = pool_y_ * 2 + dy;
            const int x = pool_x_ * 2 + dx;
            square[static_cast<std::size_t>(dy * 2 + dx)] = y < size && x < size ? cnn_trace_.conv_first[Plane3(f, y, x, size)] : 0.0f;
        }
    }
    const float largest = *std::max_element(square.begin(), square.end());
    ImGui::SameLine(0.0f, 20.0f);
    ImGui::BeginGroup();
    ImGui::TextUnformatted(L("the 2x2 square", "квадрат 2x2"));
    NumberGrid("square", square.data(), 2, 2, 56.0f, 0.0f, std::max(largest, 1e-6f), false, "%.2f");
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 20.0f);
    ImGui::BeginGroup();
    const ImVec4 after = Picture("pool_after", *pool_map_textures_[static_cast<std::size_t>(f)], ic::Image{}, 190.0f);
    const float half_pixel = after.z / static_cast<float>(std::max(1, cnn_trace_.half));
    ImGui::GetWindowDrawList()->AddRect(ImVec2(after.x + static_cast<float>(pool_x_) * half_pixel, after.y + static_cast<float>(pool_y_) * half_pixel),
                                        ImVec2(after.x + static_cast<float>(pool_x_ + 1) * half_pixel, after.y + static_cast<float>(pool_y_ + 1) * half_pixel),
                                        kPicked, 0.0f, 0, 2.0f);
    ImGui::TextDisabled(L("after: %d x %d", "після: %d x %d"), cnn_trace_.half, cnn_trace_.half);
    ImGui::EndGroup();

    Section(L("The formula", "Формула"));
    Formula(L("after = max(a, b, c, d)", "після = max(a, b, c, d)"));
    Symbols("pool_symbols", {{"a, b, c, d", L("the 4 numbers of one 2x2 square of the map", "4 числа одного квадрата 2x2 карти"),
                              Format("%.2f, %.2f, %.2f, %.2f", square[0], square[1], square[2], square[3])},
                             {"max", L("the largest of them", "найбільше з них"), Format("%.2f", largest)}});
    Big(Format("max(%.2f, %.2f, %.2f, %.2f) = %.2f", square[0], square[1], square[2], square[3], largest).c_str(), kGood);
    const float stored = cnn_trace_.pool_first[Plane3(f, pool_y_, pool_x_, cnn_trace_.half)];
    Verdict(std::abs(stored - largest) < 1e-5f, std::abs(stored - largest) < 1e-5f
                                                    ? L("The same number the network kept.", "Те саме число, що лишила мережа.")
                                                    : L("The network kept a different number.", "Мережа лишила інше число."));
}

void ExplainPanel::PageCnnSecondMaps() {
    Plain(kCnnSecondText);
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(active_.Model().get());
    if (cnn_trace_.output.empty()) {
        return;
    }
    const ic::CnnClassifier::ConvLayer& second = cnn->Second();
    const int half = cnn_trace_.half;
    const int k = second.kernel;
    const int pad = k / 2;
    Section(Format(L("The %zu maps of layer 2 (click one)", "%zu карт шару 2 (клацніть одну)"), second_map_textures_.size()).c_str());
    for (std::size_t m = 0; m < second_map_textures_.size(); ++m) {
        if (m > 0) {
            NextInRow(48.0f);
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(m));
        const ImVec4 box = Picture("second", *second_map_textures_[m], ic::Image{}, 48.0f);
        if (ImGui::IsItemClicked()) {
            second_filter_ = static_cast<int>(m);
            // Its strongest place.
            float best = -1.0f;
            for (int y = 0; y < half; ++y) {
                for (int x = 0; x < half; ++x) {
                    const float value = cnn_trace_.conv_second[Plane3(second_filter_, y, x, half)];
                    if (value > best) {
                        best = value;
                        second_x_ = x;
                        second_y_ = y;
                    }
                }
            }
        }
        if (static_cast<int>(m) == second_filter_) {
            Frame(box, kPicked);
        }
        ImGui::PopID();
        ImGui::TextDisabled("%zu", m + 1);
        ImGui::EndGroup();
    }

    const int f = second_filter_;
    Section(Format(L("Map %d at place %d, %d, taken apart", "Карта %d у місці %d, %d, розкладена"), f + 1, second_x_, second_y_).c_str());
    std::vector<float> parts(static_cast<std::size_t>(second.in_channels), 0.0f);
    for (int c = 0; c < second.in_channels; ++c) {
        for (int ky = 0; ky < k; ++ky) {
            for (int kx = 0; kx < k; ++kx) {
                const int iy = second_y_ + ky - pad;
                const int ix = second_x_ + kx - pad;
                if (iy < 0 || iy >= half || ix < 0 || ix >= half) {
                    continue;
                }
                parts[static_cast<std::size_t>(c)] += cnn_trace_.pool_first[Plane3(c, iy, ix, half)] *
                                                      second.weights[((static_cast<std::size_t>(f) * second.in_channels + c) * k + ky) * k + kx];
            }
        }
    }
    const double total = std::accumulate(parts.begin(), parts.end(), 0.0) + second.bias[static_cast<std::size_t>(f)];
    Formula(L("s = b + (part from map 1) + (part from map 2) + ... ;   point = max(0, s)",
              "s = b + (внесок карти 1) + (внесок карти 2) + ... ;   точка = max(0, s)"));
    Symbols("second_symbols",
            {{L("part from map k", "внесок карти k"),
              L("the 3x3 window of first-layer map k (after pooling) times this filter's 3x3 weights for that map, added up, "
                "exactly as on step 2",
                "вікно 3x3 карти k першого шару (після зменшення), помножене на ваги 3x3 цього фільтра для цієї карти й додане, "
                "точно як на кроці 2"),
              ""},
             {"b", L("the filter's bias", "зсув фільтра"), Format("%+.3f", second.bias[static_cast<std::size_t>(f)])}});
    ImGui::TextDisabled("%s", L("The first-layer maps that contributed most here (yellow square: the window):",
                                "Карти першого шару, що внесли тут найбільше (жовтий квадрат - вікно):"));
    int shown = 0;
    for (std::size_t c : Strongest(parts, parts.size())) {
        if (shown == 8) {
            break;
        }
        if (shown > 0) {
            NextInRow(104.0f);  // the caption is wider than the picture
        }
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(c));
        const ImVec4 box = Picture("source", *pool_map_textures_[c], ic::Image{}, 72.0f);
        const float pixel = box.z / static_cast<float>(std::max(1, half));
        ImGui::GetWindowDrawList()->AddRect(ImVec2(box.x + static_cast<float>(second_x_ - pad) * pixel, box.y + static_cast<float>(second_y_ - pad) * pixel),
                                            ImVec2(box.x + static_cast<float>(second_x_ - pad + k) * pixel, box.y + static_cast<float>(second_y_ - pad + k) * pixel),
                                            kPicked, 0.0f, 0, 1.5f);
        ImGui::PopID();
        ImGui::TextColored(parts[c] >= 0.0f ? kGood : kBad, L("map %zu: %+.2f", "карта %zu: %+.2f"), c + 1, parts[c]);
        ImGui::EndGroup();
        ++shown;
    }
    ImGui::Text(L("all %d parts together %+.3f, bias %+.3f:  s = %+.3f", "усі %d внесків разом %+.3f, зсув %+.3f:  s = %+.3f"), second.in_channels,
                total - second.bias[static_cast<std::size_t>(f)], second.bias[static_cast<std::size_t>(f)], total);
    Big(Format(L("map %d at %d, %d = max(0, %.3f) = %.3f", "карта %d у точці %d, %d = max(0, %.3f) = %.3f"), f + 1, second_x_, second_y_, total,
               std::max(0.0, total))
            .c_str(),
        kGood);
    const float stored = cnn_trace_.conv_second[Plane3(f, second_y_, second_x_, half)];
    const bool agrees = std::abs(stored - static_cast<float>(std::max(0.0, total))) < 1e-3f * (1.0f + stored);
    Verdict(agrees, agrees ? L("The same value the network put on its map.", "Те саме значення, що мережа поставила на свою карту.")
                           : L("The network's map has a different value here.", "На карті мережі тут інше значення."));
}

void ExplainPanel::PageCnnDense() {
    Plain(kCnnDenseText);
    const auto* cnn = dynamic_cast<const ic::CnnClassifier*>(active_.Model().get());
    if (cnn_trace_.output.empty()) {
        return;
    }
    Section(L("From maps to one row of numbers", "Від карт до одного ряду чисел"));
    ImGui::Text(L("%d maps x %d x %d = %zu numbers, map after map, row after row.", "%d карт x %d x %d = %zu чисел, карта за картою, рядок за рядком."),
                cnn->Second().filters, cnn_trace_.quarter, cnn_trace_.quarter, cnn_trace_.pool_second.size());
    const bool hidden_layer = !cnn_trace_.hidden.empty();
    const std::vector<float>& read_out = hidden_layer ? cnn_trace_.hidden : cnn_trace_.pool_second;
    if (hidden_layer) {
        Section(L("The dense layer", "Повнозв'язний шар"));
        ImGui::Text(L("%zu neurons, each a sum of all %zu numbers times its weights, then ReLU. How strongly each fired:",
                      "%zu нейронів, кожен - сума всіх %zu чисел, помножених на його ваги, потім ReLU. Наскільки сильно спрацював кожен:"),
                    cnn_trace_.hidden.size(), cnn_trace_.pool_second.size());
        const float largest = std::max(1e-6f, *std::max_element(cnn_trace_.hidden.begin(), cnn_trace_.hidden.end()));
        ImGui::PlotHistogram("##hidden", cnn_trace_.hidden.data(), static_cast<int>(cnn_trace_.hidden.size()), 0, nullptr, 0.0f, largest,
                             ImVec2(-1.0f, 60.0f));
        const auto silent = static_cast<std::size_t>(std::count(cnn_trace_.hidden.begin(), cnn_trace_.hidden.end(), 0.0f));
        ImGui::TextDisabled(L("%zu of them stayed silent (0).", "%zu з них промовчали (0)."), silent);
    }

    const ic::CnnClassifier::DenseLayer& dense = cnn->Dense();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(L("Class shown (* is the model's answer):", "Показаний клас (* - відповідь моделі):"));
    ClassButtons("cnn_class", active_.ClassNames(), &network_class_, prediction_.label);
    const auto c = static_cast<std::size_t>(std::clamp(network_class_, 0, static_cast<int>(dense.outputs) - 1));
    Section(Format(L("The score of class %s", "Бал класу %s"), ClassName(static_cast<int>(c))).c_str());
    Formula("z = b + v1 · h1 + v2 · h2 + ... + vM · hM");
    Symbols("cnn_output_symbols",
            {{"h1 ... hM", hidden_layer ? L("the answers of the dense layer's neurons", "відповіді нейронів повнозв'язного шару")
                                        : L("the numbers of the last maps", "числа останніх карт"),
              Format("M = %zu", read_out.size())},
             {"v1 ... vM", Format(L("the weights to class %s", "ваги до класу %s"), ClassName(static_cast<int>(c))), ""},
             {"b", L("the class's bias", "зсув класу"), Format("%+.3f", dense.bias[c])}});
    const double z = TermsTable("cnn_terms", dense.weights.data() + c * dense.inputs, read_out, dense.bias[c],
                                [&](std::size_t i) { return Format(hidden_layer ? L("neuron %zu", "нейрон %zu") : L("number %zu", "число %zu"), i + 1); },
                                L("answer h", "відповідь h"));
    const bool agrees = c < cnn_logits_.size() && std::abs(static_cast<float>(z) - cnn_logits_[c]) < 1e-3f * (1.0f + std::abs(cnn_logits_[c]));
    Verdict(agrees, agrees ? L("The same score the network computed.", "Той самий бал, що порахувала мережа.")
                           : L("The network computed a different score.", "Мережа порахувала інший бал."));
    Section(L("Every class: the same sum with its own weights", "Кожен клас: та сама сума зі своїми вагами"));
    ScoreTable("cnn_scores", cnn_logits_);
}

void ExplainPanel::PageCnnProbabilities() {
    Plain(kProbabilitiesText);
    SoftmaxWorked(cnn_logits_, &prediction_.scores);
}

// --- The answer --------------------------------------------------------------------------

void ExplainPanel::PageAnswer() {
    Plain(kAnswerText);
    Picture("answer_image", input_texture_, input_, 150.0f);
    ImGui::SameLine(0.0f, 24.0f);
    ImGui::BeginGroup();
    ImGui::TextDisabled("%s", active_.Description().c_str());
    Big(Format(L("Answer: %s", "Відповідь: %s"), ClassName(prediction_.label)).c_str(), kAccent);
    if (true_label_ < 0) {
        ImGui::TextDisabled("%s", source_ == Source::kLoaded
                                      ? L("Your own image: the true class is not known.",
                                          "Ваше власне зображення: справжній клас невідомий.")
                                      : L("The model knows other classes than this dataset: the answer cannot be checked.",
                                          "Модель знає інші класи, ніж у цьому наборі: відповідь не перевірити."));
    } else if (prediction_.label == true_label_) {
        Big(L("correct", "правильно"), kGood);
    } else {
        Big(Format(L("wrong, it is %s", "неправильно, насправді %s"), ClassName(true_label_)).c_str(), kBad);
    }
    ImGui::EndGroup();
    Section(L("The scores of every class", "Бали кожного класу"));
    if (dynamic_cast<const ic::NearestCentroidClassifier*>(active_.Model().get()) != nullptr) {
        Note({"For nearest centroid the scores below are the distances with a minus sign: the smallest distance is the "
              "largest score.",
              "Для найближчого центроїда бали нижче - це відстані зі знаком мінус: найменша відстань дає найбільший бал."});
    }
    ScoreBars(prediction_, active_.ClassNames(), true_label_, prediction_.scores.size());
}

// --- Backpropagation ------------------------------------------------------------------------

void ExplainPanel::ResetSteps() {
    trainer_.reset();
    steps_.clear();
    shown_step_ = 0;
    textures_for_step_ = -1;
    target_history_.clear();
    filter_gradient_textures_.clear();
}

void ExplainPanel::TakeSteps(int count) {
    if (!trainer_) {
        trainer_ = ic::SingleImageTrainer::Create(*active_.Model());
        if (!trainer_) {
            return;
        }
    }
    // The first step of this batch is the one shown: it is where the error is largest.
    shown_step_ = static_cast<int>(steps_.size());
    for (int i = 0; i < count; ++i) {
        steps_.push_back(trainer_->Step(features_, target_, rate_scale_));
        const ic::BackpropStep& step = steps_.back();
        if (target_history_.empty() && !step.before.empty()) {
            target_history_.push_back(step.before[static_cast<std::size_t>(target_)]);
        }
        if (!step.after.empty()) {
            target_history_.push_back(step.after[static_cast<std::size_t>(target_)]);
        }
    }
}

void ExplainPanel::UploadFilterGradients() {
    if (textures_for_step_ == shown_step_) {
        return;
    }
    textures_for_step_ = shown_step_;
    filter_gradient_textures_.clear();
    const ic::BackpropStep& step = steps_[static_cast<std::size_t>(shown_step_)];
    const std::size_t filter_size = static_cast<std::size_t>(step.in_channels) * static_cast<std::size_t>(step.kernel) *
                                    static_cast<std::size_t>(step.kernel);
    for (int f = 0; filter_size > 0 && f < step.filters; ++f) {
        auto texture = std::make_unique<Texture>();
        texture->Upload(ic::FilterToImage(step.first_filter_gradient.data() + static_cast<std::size_t>(f) * filter_size, step.in_channels, step.kernel));
        filter_gradient_textures_.push_back(std::move(texture));
    }
}

void ExplainPanel::PageBackprop() {
    Headline(L("This is how the model learns. Choose the class that is right, press \"One step\", and the model nudges all its "
               "weights a little so that this class becomes more likely. Training is this step, repeated thousands of times.",
               "Так модель навчається. Оберіть правильний клас, натисніть «Один крок» - і модель трохи підправить усі свої ваги, "
               "щоб цей клас став імовірнішим. Навчання - це цей крок, повторений тисячі разів."));

    Section(L("Try it", "Спробуйте"));
    ImGui::SetNextItemWidth(150.0f);
    if (ImGui::BeginCombo(L("Target class", "Цільовий клас"), ClassName(target_), ImGuiComboFlags_HeightLargest)) {
        for (std::size_t c = 0; c < prediction_.scores.size(); ++c) {
            if (ImGui::Selectable(ClassName(static_cast<int>(c)), static_cast<int>(c) == target_)) {
                // A new target is a new lesson: the copy starts again from the real model.
                target_ = static_cast<int>(c);
                ResetSteps();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(150.0f);
    ImGui::SliderFloat(L("Step size", "Розмір кроку"), &rate_scale_, 0.001f, 1.0f, "x %.3f", ImGuiSliderFlags_Logarithmic);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", L("A fraction of the model's own learning rate. One image is a batch of one, so at x 1 a network\n"
                                  "often jumps to certainty in a single step; a smaller step shows the same descent gradually.",
                                  "Частка власної швидкості навчання моделі. Одне зображення - це пакет з одного, тож на x 1\n"
                                  "мережа часто за один крок стрибає до впевненості; менший крок показує той самий спуск поступово."));
    }
    ImGui::SameLine();
    if (ImGui::Button(L("One step", "Один крок"))) {
        TakeSteps(1);
    }
    ImGui::SameLine();
    if (ImGui::Button(L("10 steps", "10 кроків"))) {
        TakeSteps(10);
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!trainer_);
    if (ImGui::Button(L("Reset", "Скинути"))) {
        ResetSteps();
    }
    ImGui::EndDisabled();
    if (true_label_ >= 0 && target_ != true_label_) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kBad, "%s",
                           L("The target is not this image's true class: the model is being taught a wrong answer, to show that it "
                             "learns whatever it is told.",
                             "Ціль - не справжній клас зображення: модель вчать неправильної відповіді, щоб показати, що вона "
                             "вивчає те, що їй кажуть."));
        ImGui::PopTextWrapPos();
    }
    if (steps_.empty() || steps_.front().before.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("%s", L("Press One step.", "Натисніть «Один крок»."));
        return;
    }

    const auto wanted = static_cast<std::size_t>(target_);
    Big(Format(L("steps: %zu;  probability of %s %.3g -> %.3g", "кроків: %zu;  ймовірність %s %.3g -> %.3g"), steps_.size(), ClassName(target_),
               steps_.front().before[wanted], steps_.back().after[wanted])
            .c_str(),
        steps_.back().after[wanted] >= steps_.front().before[wanted] ? kGood : kBad);
    if (steps_.front().before[wanted] > 0.99f) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kWarn, "%s", L("The model is already almost certain of this class, so there is little left to learn. Choose another "
                                          "target class to watch it learn.",
                                          "Модель уже майже впевнена в цьому класі, тож вчитися майже нічому. Оберіть інший цільовий клас, "
                                          "щоб побачити, як вона вчиться."));
        ImGui::PopTextWrapPos();
    }
    if (target_history_.size() > 1) {
        // The error -ln(p) rather than p: for a confident model p can stay at millionths
        // for many steps while the error is already falling steadily.
        std::vector<float> errors(target_history_.size());
        for (std::size_t i = 0; i < errors.size(); ++i) {
            errors[i] = std::max(0.0f, -std::log(std::max(target_history_[i], 1e-30f)));
        }
        const auto [low, high] = std::minmax_element(errors.begin(), errors.end());
        const std::string overlay = Format(L("error L after each step: %.2f -> %.2f", "помилка L після кожного кроку: %.2f -> %.2f"), errors.front(), errors.back());
        ImGui::PlotLines("##history", errors.data(), static_cast<int>(errors.size()), 0, overlay.c_str(), std::max(0.0f, *low - 0.1f), *high + 0.1f,
                         ImVec2(-1.0f, 70.0f));
    }
    if (steps_.size() > 1) {
        int shown = shown_step_ + 1;
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::SliderInt(L("Step shown in detail", "Показаний крок"), &shown, 1, static_cast<int>(steps_.size()))) {
            shown_step_ = shown - 1;
        }
    }
    shown_step_ = std::clamp(shown_step_, 0, static_cast<int>(steps_.size()) - 1);
    UploadFilterGradients();

    const ic::BackpropStep& step = steps_[static_cast<std::size_t>(shown_step_)];
    const auto target = static_cast<std::size_t>(step.target);
    const float loss_before = std::max(0.0f, step.loss_before);  // -ln(1) prints as -0
    const float loss_after = std::max(0.0f, step.loss_after);

    if (!Details("backprop")) {
        return;
    }
    Note(kBackpropText);
    Section(L("1. How wrong the model is", "1. Наскільки модель помиляється"));
    Formula("L = −ln p");
    Symbols("loss_symbols",
            {{"p", Format(L("the probability the model gives the target class %s", "ймовірність, яку модель дає цільовому класу %s"), ClassName(step.target)),
              Format("%.4g", step.before[target])},
             {"ln", L("the natural logarithm; −ln p is 0 when p = 1 and grows without limit as p falls to 0",
                      "натуральний логарифм; −ln p дорівнює 0, коли p = 1, і росте без меж, коли p падає до 0"),
              ""},
             {"L", L("the error: the smaller, the better", "помилка: що менша, то краще"), Format("%.3f", loss_before)}});

    Section(L("2. The error at the output", "2. Помилка на виході"));
    Formula(L("error of a class = p − y", "помилка класу = p − y"));
    Symbols("error_symbols", {{"p", L("the probability the model gave the class", "ймовірність, яку модель дала класу"), ""},
                              {"y", L("the wanted answer: 1 for the target class, 0 for every other", "бажана відповідь: 1 для цільового класу, 0 для кожного іншого"), ""}});
    if (ImGui::BeginTable("error", 3, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn(L("class", "клас"), ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("bar");
        ImGui::TableSetupColumn(L("value", "значення"), ImGuiTableColumnFlags_WidthFixed, 70.0f);
        for (std::size_t c = 0; c < step.output_error.size(); ++c) {
            const float error = step.output_error[c];
            if (std::abs(error) < 0.005f && c != target) {
                continue;
            }
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(ClassName(static_cast<int>(c)));
            ImGui::TableSetColumnIndex(1);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float width = ImGui::GetContentRegionAvail().x;
            const float middle = at.x + width * 0.5f;
            ImGui::Dummy(ImVec2(width, ImGui::GetTextLineHeight()));
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddLine(ImVec2(middle, at.y), ImVec2(middle, at.y + ImGui::GetTextLineHeight()), IM_COL32(150, 150, 170, 120));
            const float end = middle + error * width * 0.5f;
            draw->AddRectFilled(ImVec2(std::min(middle, end), at.y + 2.0f), ImVec2(std::max(middle, end), at.y + 2.0f + ImGui::GetTextLineHeight() * 0.7f),
                                error < 0.0f ? ImGui::GetColorU32(kGood) : ImGui::GetColorU32(kBad));
            ImGui::TableSetColumnIndex(2);
            ImGui::TextDisabled("%+.4f", error);
        }
        ImGui::EndTable();
    }
    ImGui::TextDisabled("%s", L("green (minus): this probability should go up; red (plus): should go down; classes near 0 are left out",
                                "зелене (мінус) - ця ймовірність має зрости; червоне (плюс) - має зменшитись; класи біля 0 не показано"));

    Section(L("3. Back through the layers", "3. Назад крізь шари"));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(L("The error travels back from the output, layer by layer. On the way every weight gets its gradient: how much "
                             "the error L would grow if that weight grew a little. The bars show how large the gradients of each layer are.",
                             "Помилка йде назад від виходу, шар за шаром. Дорогою кожна вага отримує свій градієнт: наскільки зросла б "
                             "помилка L, якби ця вага трохи зросла. Смужки показують, наскільки великі градієнти кожного шару."));
    ImGui::PopTextWrapPos();
    float largest = 0.0f;
    for (const ic::LayerStep& layer : step.layers) {
        largest = std::max(largest, layer.gradient_size);
    }
    for (std::size_t i = 0; i < step.layers.size(); ++i) {
        const ic::LayerStep& layer = step.layers[i];
        ImGui::TextDisabled(i == 0 ? "   " : " <-");
        ImGui::SameLine();
        ImGui::ProgressBar(largest > 0.0f ? layer.gradient_size / largest : 0.0f, ImVec2(140.0f, 0.0f), "");
        ImGui::SameLine();
        ImGui::TextUnformatted(LocalLayerName(layer.name).c_str());
        ImGui::SameLine();
        ImGui::TextDisabled(L("(%zu weights, gradient %.2e)", "(%zu ваг, градієнт %.2e)"), layer.parameters, layer.gradient_size);
    }
    if (!filter_gradient_textures_.empty()) {
        ImGui::TextDisabled("%s", L("how each first-layer filter is corrected (red: the weight goes down, blue: up)",
                                    "як виправляється кожен фільтр першого шару (червоне - вага зменшується, синє - зростає)"));
        for (std::size_t i = 0; i < filter_gradient_textures_.size(); ++i) {
            if (i > 0) {
                NextInRow(30.0f);
            }
            ImGui::PushID(static_cast<int>(i));
            Picture("gradient", *filter_gradient_textures_[i], ic::Image{}, 30.0f);
            ImGui::PopID();
        }
    }

    Section(L("4. Every weight takes a small step", "4. Кожна вага робить малий крок"));
    Formula(L("new w = w − η · gradient", "нова w = w − η · градієнт"));
    Symbols("step_symbols",
            {{"w", L("any weight of the model", "будь-яка вага моделі"), ""},
             {L("gradient", "градієнт"), L("how much L grows when w grows (from part 3)", "наскільки росте L, коли росте w (з частини 3)"), ""},
             {"η", L("the step size: the model's learning rate times the slider above", "розмір кроку: швидкість навчання моделі, помножена на повзунок вище"),
              Format("%.3g", step.learning_rate)},
             {"−", L("against the gradient: the way in which the error falls", "проти градієнта: у той бік, де помилка зменшується"), ""}});

    Section(L("5. The result", "5. Результат"));
    const float gain = step.after[target] - step.before[target];
    Big(Format(L("probability of %s: %.3g -> %.3g;  error L: %.3f -> %.3f", "ймовірність %s: %.3g -> %.3g;  помилка L: %.3f -> %.3f"), ClassName(step.target),
               step.before[target], step.after[target], loss_before, loss_after)
            .c_str(),
        gain >= 0.0f ? kGood : kBad);
}

}  // namespace gui
