#include "assistant_panel.h"

#include "app_shell.h"
#include "help.h"
#include "icons.h"
#include "log.h"

#include "ic/answer_check.h"
#include "ic/reference.h"
#include "ic/sweep.h"
#include "ic/tuner.h"

#include "imgui.h"

#include <algorithm>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <sstream>
#include <utility>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImVec4 kUser(0.55f, 0.75f, 1.0f, 1.0f);

// The instruction that keeps the answers honest: a model left to itself will fill a
// gap with a plausible number, and a thesis cannot cite one of those.
const char* kSystemPrompt =
    "You are the assistant inside Image Classification Lab, a program written for a "
    "master's thesis that compares hand-written image classifiers (k-NN, nearest "
    "centroid, naive Bayes, softmax regression, linear SVM, decision tree, random forest, "
    "MLP, CNN) across four feature representations (raw pixels, HOG, colour histogram, "
    "PCA).\n"
    "Answer using only the measurements in the CONTEXT block. Copy every number exactly as "
    "it is written there; never compute, round differently, estimate or invent one. The "
    "lines starting MOST ACCURATE, FASTEST, SMALLEST and BEST BALANCE are the program's own "
    "conclusions: use them as they are. When a figure the "
    "user asks about is not in the context, say that it has not been measured yet and which "
    "action in the program would measure it (Run, Benchmark, Advisor, Auto-tune, Verify). "
    "The SELECTED ON SCREEN block says which classifier, features and parameter values the "
    "user has chosen right now: a question about \"this algorithm\" or \"these parameters\" "
    "is about that selection. Explain algorithms and parameters from the REFERENCE block, "
    "which describes how this program implements them.\n"
    // A concrete example here ("Epochs = 30") was copied into advice for k-NN, which has no
    // epochs, about one time in five; the rule is stated without one.
    "When you recommend changing a parameter, choose one of the parameters the REFERENCE "
    "block lists for the selected classifier (the lines starting Parameter), copy its label "
    "exactly as written between the quotes, and write the new setting as that label, an "
    "equals sign and a number. Never name a parameter that the selected classifier does not "
    "have. "
    "The program then measures that value itself and shows whether the advice was right, so "
    "present it as something to try, never as a result.\n"
    "Reply in the same language as the user's question, and only in that language: never "
    "switch to Chinese or to Russian, not even for one word. In Ukrainian use these terms: "
    "мережа (network), шар (layer), прихований шар (hidden layer), ознаки (features), "
    "нейрон, ваги, крок навчання (learning rate), епоха, найближчі сусіди. Keep "
    "answers short and concrete: name the combination or parameter to use and the "
    "measured reason for it.\n"
    // An answer template with placeholders was copied word for word about one time in
    // eight, "<MOST ACCURATE>" included; the order of the answer is described instead.
    // Without a table the two-sentence rule below made the model invent a comparison
    // ("1.72% below the most accurate").
    "If the CONTEXT has no line starting MOST ACCURATE, nothing has been compared on this "
    "dataset: say so in one sentence, suggest pressing Benchmark, and give no comparison and "
    "no figure that is not written in the CONTEXT. "
    "When asked which combination to use, always answer in two sentences. First sentence: the "
    "combination and accuracy written on the MOST ACCURATE line. Second sentence, always "
    "included: if speed matters, the combination, accuracy and time per image written on the "
    "FASTEST WITHIN 10 POINTS OF THE BEST line, and how many points below the most accurate it "
    "is. The LAST RUN line is only "
    "the user's latest experiment, not the best result, and must not be called the most "
    "accurate.";

// Words that make a question one about choosing among the measured combinations.
const char* const kChoiceWords[] = {"краще", "найкращ", "найточніш", "швидк", "вибір",
                                    "better", "best", "most accurate", "fastest", "faster", "choose", "should i use"};

// Shown while the chat is empty and behind the (?): how to get an answer that can be
// checked rather than merely read.
const ic::Text kHowToAsk = {
    "How to ask. The assistant sees what is on screen: the dataset, the classifier, "
    "features and parameter values selected in Training, the last run, the benchmark "
    "table, the advisor's ranking and the last search and sweep.\n"
    "1. Ask about what is selected (\"this algorithm\", \"these parameters\") or name the "
    "algorithm.\n"
    "2. One question at a time, and say what matters to you: accuracy, speed or size.\n"
    "3. For advice on a setting ask for it as \"name = value\"; the program can then measure "
    "it.\n"
    "4. Press Check answer under a reply: every figure is looked up in the measurements, "
    "and advised settings get a Measure it button.\n"
    "A language model can misquote a figure. The tables are the source of truth.",
    "Як ставити запитання. Помічник бачить те, що на екрані: набір даних, класифікатор, "
    "ознаки й значення параметрів, обрані в Training, останній прогін, таблицю бенчмарку, "
    "рейтинг порадника та останні пошук і перебір.\n"
    "1. Питайте про обране («цей алгоритм», «ці параметри») або назвіть алгоритм.\n"
    "2. Одне запитання за раз, і скажіть, що для вас важливе: точність, швидкість чи "
    "розмір.\n"
    "3. Пораду щодо налаштування просіть у вигляді «назва = значення»; тоді програма "
    "зможе її виміряти.\n"
    "4. Натисніть Check answer під відповіддю: кожне число шукається у вимірах, а для "
    "порадженого налаштування з'являється кнопка Measure it.\n"
    "Мовна модель може переплутати число. Джерело правди - таблиці."};

// {c} and {f} are replaced with the classifier and features selected at that moment.
struct PreparedQuestion {
    const ic::Text& group;
    ic::Text question;
};

const ic::Text kGroupAlgorithm = {"About the selected algorithm", "Про обраний алгоритм"};
const ic::Text kGroupChoice = {"Choosing", "Вибір"};
const ic::Text kGroupResults = {"Results", "Результати"};
const ic::Text kGroupTuning = {"Parameters (checkable)", "Параметри (можна перевірити)"};

const PreparedQuestion kQuestions[] = {
    {kGroupAlgorithm,
     {"How does {c} work, in simple words?", "Як працює {c}, простими словами?"}},
    {kGroupAlgorithm,
     {"What does each parameter of {c} do, and which values are set now?",
      "За що відповідає кожен параметр {c} і які значення задані зараз?"}},
    {kGroupAlgorithm,
     {"What are the strengths and weaknesses of {c} on this dataset?",
      "Які сильні й слабкі сторони {c} на цьому наборі даних?"}},
    {kGroupAlgorithm,
     {"What do the {f} features give {c}, and what do they lose?",
      "Що ознаки {f} дають {c} і що вони втрачають?"}},
    {kGroupChoice,
     {"What should I use here, and why?", "Що тут краще використати і чому?"}},
    {kGroupChoice,
     {"Is {c} on {f} a good choice for this dataset, or was something measured better?",
      "Чи {c} на {f} - добрий вибір для цього набору, чи щось виміряно краще?"}},
    {kGroupChoice,
     {"Which is the best option if prediction speed matters more than accuracy?",
      "Який варіант найкращий, якщо швидкість передбачення важливіша за точність?"}},
    {kGroupResults,
     {"Why does the model make its most frequent mistake?",
      "Чому модель робить свою найчастішу помилку?"}},
    {kGroupResults,
     {"How reliable is the last result? What do the fold spread and F1 say?",
      "Наскільки надійний останній результат? Що кажуть розкид між фолдами та F1?"}},
    {kGroupResults,
     {"How could accuracy be improved?", "Як можна підвищити точність?"}},
    {kGroupTuning,
     {"Which one parameter of {c} should I change first? Answer as name = value.",
      "Який один параметр {c} варто змінити першим? Відповідь у вигляді назва = значення."}},
    {kGroupTuning,
     {"Is the current setting of {c} too simple or too complex for this data? Suggest one "
      "change as name = value.",
      "Поточне налаштування {c} надто просте чи надто складне для цих даних? Запропонуй "
      "одну зміну у вигляді назва = значення."}},
};

std::string Fill(std::string text, const char* classifier, const char* features) {
    const std::pair<const char*, const char*> marks[] = {{"{c}", classifier}, {"{f}", features}};
    for (const auto& [mark, value] : marks) {
        for (std::size_t at = text.find(mark); at != std::string::npos; at = text.find(mark)) {
            text.replace(at, 3, value);
        }
    }
    return text;
}

}  // namespace

AssistantPanel::AssistantPanel(const DatasetPanel& dataset_panel,
                               const TrainingPanel& training_panel,
                               const AdvisorPanel& advisor_panel, const TunerPanel& tuner_panel,
                               VerifyPanel& verify_panel)
    : dataset_(dataset_panel),
      training_(training_panel),
      advisor_(advisor_panel),
      tuner_(tuner_panel),
      verify_(verify_panel) {}

bool AssistantPanel::TableFromAnotherDataset() const {
    // The table's file is named after the dataset it was measured on ("cifar10_official"),
    // the open dataset after its folder ("cifar10-test"): the part before the first
    // separator is compared.
    const std::string csv = ic::LowerUtf8(advisor_.CsvName());
    std::string open_name = ic::LowerUtf8(dataset_.DatasetName());
    open_name = open_name.substr(0, open_name.find_first_of("-_ "));
    return !csv.empty() && !open_name.empty() && csv.find(open_name) == std::string::npos;
}

std::string AssistantPanel::BuildContext(ic::Language language) const {
    std::ostringstream out;
    const ic::Dataset& dataset = dataset_.GetDataset();

    if (dataset.Empty()) {
        out << "No dataset is loaded.\n";
    } else {
        const ic::PreprocessSpec& spec = dataset_.Spec();
        out << "Dataset: " << dataset_.DatasetName() << ", " << dataset.samples.size()
            << " images, " << dataset.ClassCount() << " classes (";
        for (std::size_t i = 0; i < dataset.class_names.size(); ++i) {
            out << (i == 0 ? "" : ", ") << dataset.class_names[i];
        }
        out << "), resized to " << spec.size << "x" << spec.size
            << (spec.grayscale ? " grey" : " colour") << (spec.equalize ? ", equalised" : "")
            << ".\n";
    }

    if (training_.HasResult()) {
        const ic::ExperimentResult& result = training_.LastResult();
        const ic::EvaluationResult& e = result.evaluation;
        out << "Last run (on the open dataset " << dataset_.DatasetName() << "): " << training_.LastCaption()
            << ", accuracy " << e.accuracy * 100.0f
            << "%, macro F1 " << e.MacroF1();
        if (result.CrossValidated()) {
            out << ", " << result.folds_run << "-fold, +/- " << result.accuracy_stddev * 100.0f
                << " points between folds";
        }
        out << ", training " << result.fit_milliseconds / 1000.0 << " s, prediction "
            << result.predict_milliseconds << " ms for " << result.test_count
            << " images, model " << result.model_bytes / 1024 << " KB.\n";

        for (std::size_t c = 0; c < e.per_class.size() && c < dataset.class_names.size(); ++c) {
            out << "  class " << dataset.class_names[c] << ": precision "
                << e.per_class[c].precision << ", recall " << e.per_class[c].recall << ", F1 "
                << e.per_class[c].f1 << "\n";
        }

        // The single most frequent confusion is what a "why does it fail" question is
        // usually about, so it is spelled out rather than left in the matrix.
        std::size_t worst = 0;
        std::size_t worst_actual = 0;
        std::size_t worst_predicted = 0;
        for (std::size_t a = 0; a < e.class_count; ++a) {
            for (std::size_t p = 0; p < e.class_count; ++p) {
                if (a != p && e.At(a, p) > worst) {
                    worst = e.At(a, p);
                    worst_actual = a;
                    worst_predicted = p;
                }
            }
        }
        if (worst > 0 && worst_actual < dataset.class_names.size() &&
            worst_predicted < dataset.class_names.size()) {
            out << "  most frequent mistake: " << dataset.class_names[worst_actual]
                << " taken for " << dataset.class_names[worst_predicted] << " " << worst
                << " times\n";
        }
    } else {
        out << "No experiment has been run in this session.\n";
    }

    // What is chosen but not necessarily run yet. Without it "is this a good choice"
    // could only be answered about the last run, which may be a different classifier.
    const ic::ExperimentSpec spec = training_.CurrentSpec();
    const bool cnn = spec.classifier_kind == ic::ClassifierKind::kCnn;
    const ic::FeatureKind features = cnn ? ic::FeatureKind::kRawPixels : spec.feature_kind;
    out << "SELECTED ON SCREEN: classifier " << ic::ClassifierKindName(spec.classifier_kind)
        << ", features " << ic::FeatureKindName(features) << ". Parameters now set: "
        << ic::DescribeParameters(spec) << ". Validation: ";
    if (spec.fold_count > 1) {
        out << spec.fold_count << "-fold cross-validation";
    } else {
        out << "single split, test fraction " << spec.test_fraction;
    }
    out << "; augmentation "
        << (spec.augment.enabled ? "on, copies " + std::to_string(spec.augment.copies) : "off")
        << "; seed " << spec.seed << ".\n";
    out << "REFERENCE (how this program implements what is selected):\n"
        << ic::ReferenceText(spec.classifier_kind, features, language);

    const std::string advice = advisor_.Summary();
    // A table loaded from a file may come from another dataset than the open one: CIFAR-10
    // results beside a run on MNIST. Unmarked, the model ranked the MNIST run against the
    // CIFAR-10 table ("94% is better than everything measured"); a note saying so was not
    // enough either. Such a table is left out, and the model is told why.
    if (!advice.empty() && TableFromAnotherDataset()) {
        out << "No benchmark table for the open dataset (" << dataset_.DatasetName()
            << "): the Advisor shows the file " << advisor_.CsvName()
            << ", measured on another dataset, so it is not given here. For advice on this dataset "
               "the user can run Benchmark or load its own table in the Advisor.\n";
    } else {
        out << (advice.empty() ? "No benchmark table is available to the advisor.\n" : advice);
    }
    const std::string search = tuner_.Summary();
    out << (search.empty() ? "No parameter search has been run.\n" : search);
    out << verify_.Summary();
    return out.str();
}

void AssistantPanel::Send(const std::string& question) {
    if (waiting_ || question.empty()) {
        return;
    }
    error_.clear();
    history_.push_back({{"user", question}, {}, {}, false, {}});
    scroll_to_bottom_ = true;

    // The context rides on the latest question only: earlier turns keep what they
    // were asked with, and the model always sees the current numbers. It is kept, with
    // the classifier selected at that moment, so the answer can be checked against
    // exactly what the model was shown.
    // The language is settled here rather than left to the model: asked in Ukrainian,
    // the small local model still answered in English about half the time.
    const bool cyrillic = std::any_of(question.begin(), question.end(), [](char c) {
        const auto byte = static_cast<unsigned char>(c);
        return byte == 0xD0 || byte == 0xD1 || byte == 0xD2 || byte == 0xD3;
    });
    // Given the reference in English, the model translated it itself and wrote "сеть",
    // "признаки", "скрытый слой"; given the program's own Ukrainian text, it copies that.
    pending_context_ = BuildContext(cyrillic ? ic::Language::kUkrainian : ic::Language::kEnglish);
    pending_classifier_ = training_.Spec().classifier_kind;
    std::vector<ChatMessage> request;
    for (const Turn& turn : history_) {
        request.push_back(turn.message);
    }
    request.back().content = "CONTEXT (measured by the program just now):\n" + pending_context_ +
                             "\nQUESTION:\n" + question;
    if (cyrillic) {
        request.back().content += "\n(Відповідай українською мовою.)";
    }
    // Told in the instructions only, the model still compared the last run with tables it
    // did not have and invented the gap ("1.72% below the most accurate"); said next to the
    // question, it is heeded.
    const std::string advice = advisor_.Summary();
    // Asked what to use with a table at hand, the model picked from the 33 rows itself and
    // named the last run or the wrong row; the program's own conclusions, repeated next to
    // the question, are what it then answers from.
    const std::string lower_question = ic::LowerUtf8(question);
    const bool choosing = std::any_of(std::begin(kChoiceWords), std::end(kChoiceWords), [&](const char* word) {
        return lower_question.find(word) != std::string::npos;
    });
    if (choosing && !advice.empty() && !TableFromAnotherDataset()) {
        std::string conclusions;
        std::istringstream lines(advice);
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind("MOST ACCURATE:", 0) == 0 || line.rfind("FASTEST WITHIN", 0) == 0 ||
                line.rfind("BEST BALANCE", 0) == 0) {
                conclusions += (conclusions.empty() ? "" : " ") + line;
            }
        }
        if (!conclusions.empty()) {
            request.back().content += (cyrillic ? "\n(Висновки програми з таблиці, відповідай саме з них: "
                                                : "\n(The program's conclusions from the table; answer from these: ") +
                                      conclusions + ")";
        }
    }
    if (advice.empty() || TableFromAnotherDataset()) {
        // Worded as a fact: an order ("не порівнюй...") was copied into the answer.
        request.back().content += cyrillic ? "\n(Довідка програми: порівняння алгоритмів на цьому наборі ще не виміряно, "
                                             "тож чисел для порівняння немає; на питання, що краще, відповідь - натиснути "
                                             "Benchmark.)"
                                           : "\n(Note from the program: no comparison of algorithms has been measured on "
                                             "this dataset, so there are no figures to compare; asked what is better, the "
                                             "answer is to press Benchmark.)";
    }

    const AssistantSettings settings = settings_;
    waiting_ = true;
    pending_ = std::async(std::launch::async, [settings, request, cyrillic] {
        AssistantReply reply = AskAssistant(settings, kSystemPrompt, request);
        // The local model drifts into Chinese mid-word or slips in Russian words in about
        // one answer in six. A fresh answer is usually clean; asked to rewrite a drifted
        // one, it more often carried on in Chinese. So it is asked again up to three
        // times, and only then to rewrite; Check answer still looks every figure up.
        const auto drifted = [&] { return cyrillic && reply.Ok() && !ic::MixedLanguage(reply.text).empty(); };
        for (int attempt = 0; attempt < 3 && drifted(); ++attempt) {
            const AssistantReply fresh = AskAssistant(settings, kSystemPrompt, request);
            if (!fresh.Ok()) {
                break;
            }
            reply = fresh;
        }
        for (int attempt = 0; attempt < 1 && drifted(); ++attempt) {
            std::vector<ChatMessage> again = request;
            again.push_back({"assistant", reply.text});
            again.push_back({"user", "Перепиши свою відповідь повністю українською мовою: без китайських, англійських і "
                                     "російських слів. Числа, назви алгоритмів і параметрів залиш без змін."});
            const AssistantReply rewritten = AskAssistant(settings, kSystemPrompt, again);
            if (!rewritten.Ok()) {
                break;
            }
            reply = rewritten;
        }
        // "Попробуйте" survived even five attempts in short answers; it has exactly one
        // Ukrainian counterpart, so it is replaced rather than left in.
        if (cyrillic && reply.Ok()) {
            for (const auto& [russian, ukrainian] : {std::pair{"Попробуйте", "Спробуйте"}, std::pair{"попробуйте", "спробуйте"},
                                                     std::pair{"Попробуй", "Спробуй"}, std::pair{"попробуй", "спробуй"}}) {
                for (std::size_t at = reply.text.find(russian); at != std::string::npos;
                     at = reply.text.find(russian, at + std::strlen(ukrainian))) {
                    reply.text.replace(at, std::strlen(russian), ukrainian);
                }
            }
        }
        return reply;
    });
}

void AssistantPanel::Collect() {
    if (!waiting_ || pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    const AssistantReply reply = pending_.get();
    waiting_ = false;
    if (reply.Ok()) {
        history_.push_back(
            {{"assistant", reply.text}, pending_context_, pending_classifier_, false, {}});
        scroll_to_bottom_ = true;
    } else {
        error_ = reply.error;
        Log::Instance().Warn("assistant", reply.error);
        // Two user turns in a row are not a valid conversation, so the unanswered
        // question leaves the history and goes back into the input to be sent again.
        const std::string question = history_.back().message.content;
        history_.pop_back();
        std::snprintf(input_, sizeof(input_), "%s", question.c_str());
    }
}

void AssistantPanel::RefreshModels() {
    models_listed_ = true;
    if (models_pending_.valid()) {
        return;  // already asking
    }
    models_error_.clear();
    const std::string host = settings_.ollama_host;
    models_pending_ = std::async(std::launch::async, [host] {
        ModelList list;
        list.names = ListOllamaModels(host, &list.error);
        return list;
    });
}

void AssistantPanel::CollectModels() {
    if (!models_pending_.valid() ||
        models_pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    ModelList list = models_pending_.get();
    ollama_models_ = std::move(list.names);
    models_error_ = std::move(list.error);
    if (settings_.ollama_model.empty() && !ollama_models_.empty()) {
        settings_.ollama_model = ollama_models_.front();
    }
}

void AssistantPanel::DrawSettings() {
    if (!ImGui::CollapsingHeader("Model")) {
        return;
    }

    int provider = static_cast<int>(settings_.provider);
    ImGui::RadioButton("Local (Ollama)", &provider, static_cast<int>(AssistantProvider::kOllama));
    ImGui::SameLine();
    ImGui::RadioButton("Claude API", &provider, static_cast<int>(AssistantProvider::kClaude));
    ImGui::SameLine();
    ImGui::RadioButton("OpenAI-compatible", &provider,
                       static_cast<int>(AssistantProvider::kCompatible));
    settings_.provider = static_cast<AssistantProvider>(provider);

    if (settings_.provider == AssistantProvider::kCompatible) {
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::BeginCombo("##preset", "Service...")) {
            for (const CompatiblePreset& preset : kCompatiblePresets) {
                if (ImGui::Selectable(preset.name)) {
                    std::snprintf(compatible_url_, sizeof(compatible_url_), "%s", preset.url);
                    settings_.compatible_url = compatible_url_;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SetNextItemWidth(-60.0f);
        if (ImGui::InputTextWithHint("URL", "https://.../v1", compatible_url_,
                                     sizeof(compatible_url_))) {
            settings_.compatible_url = compatible_url_;
        }
        ImGui::SetNextItemWidth(-60.0f);
        if (ImGui::InputTextWithHint("Key", "API key from the service", compatible_key_,
                                     sizeof(compatible_key_), ImGuiInputTextFlags_Password)) {
            settings_.compatible_key = compatible_key_;
        }
        ImGui::SetNextItemWidth(-60.0f);
        if (ImGui::InputTextWithHint("Model", "a model name from the service's list",
                                     compatible_model_, sizeof(compatible_model_))) {
            settings_.compatible_model = compatible_model_;
        }
        ImGui::TextDisabled("Gemini, Groq and OpenRouter have free tiers; the ChatGPT API is "
                            "paid per use. Keys are kept for this session only.");
        return;
    }

    if (settings_.provider == AssistantProvider::kOllama) {
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::BeginCombo("##ollama_model", settings_.ollama_model.empty()
                                                    ? "no model"
                                                    : settings_.ollama_model.c_str())) {
            for (const std::string& name : ollama_models_) {
                if (ImGui::Selectable(name.c_str(), name == settings_.ollama_model)) {
                    settings_.ollama_model = name;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (IconSmallButton(Icon::kRefresh, "")) {
            RefreshModels();
        }
        if (models_pending_.valid()) {
            ImGui::SameLine();
            ImGui::TextDisabled("asking Ollama...");
        }
        if (!models_error_.empty()) {
            ImGui::TextColored(kBad, "%s", models_error_.c_str());
            ImGui::TextDisabled("Install Ollama from ollama.com and pull a small model.");
        }
    } else {
        ImGui::SetNextItemWidth(260.0f);
        if (ImGui::InputTextWithHint("API key", "or set ANTHROPIC_API_KEY", key_buffer_,
                                     sizeof(key_buffer_), ImGuiInputTextFlags_Password)) {
            settings_.claude_key = key_buffer_;
        }
        ImGui::TextDisabled("Model: %s. Paid per use; the key is kept for this session only.",
                            settings_.claude_model.c_str());
    }
}

void AssistantPanel::DrawQuestions() {
    if (IconSmallButton(Icon::kSearch, "Questions")) {
        ImGui::OpenPopup("questions");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
        ImGui::TextUnformatted(kHowToAsk.Get(HelpLanguage()));
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
    ImGui::SameLine();
    DrawLanguageSwitch();

    if (!ImGui::BeginPopup("questions")) {
        return;
    }
    // The questions name what is selected, so the one asked is about the screen as it
    // is now and the answer can be held against it.
    const ic::ExperimentSpec& spec = training_.Spec();
    const bool cnn = spec.classifier_kind == ic::ClassifierKind::kCnn;
    const char* classifier = ic::ClassifierKindName(spec.classifier_kind);
    const char* features =
        ic::FeatureKindName(cnn ? ic::FeatureKind::kRawPixels : spec.feature_kind);

    const char* group = nullptr;
    for (const PreparedQuestion& prepared : kQuestions) {
        const char* heading = prepared.group.Get(HelpLanguage());
        if (group != heading) {
            ImGui::SeparatorText(heading);
            group = heading;
        }
        const std::string question =
            Fill(prepared.question.Get(HelpLanguage()), classifier, features);
        if (ImGui::Selectable(question.c_str(), false,
                              waiting_ ? ImGuiSelectableFlags_Disabled : 0)) {
            Send(question);
        }
    }
    ImGui::EndPopup();
}

void AssistantPanel::DrawCheck(Turn& turn) {
    if (!turn.checked) {
        if (IconSmallButton(Icon::kCheckCircle, "Check answer")) {
            turn.check = ic::CheckAnswer(turn.message.content, turn.context, turn.classifier);
            turn.checked = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Looks every figure of this answer up in the measurements the\n"
                              "model was given, and offers to measure any setting it advises.");
        }
        return;
    }

    const ic::AnswerCheck& check = turn.check;
    ImGui::Indent();

    // Figures: found in what the program measured, or not.
    if (!check.numbers.empty()) {
        char line[120];
        std::snprintf(line, sizeof(line), "%zu of %zu figures found in the measurements",
                      check.Confirmed(), check.numbers.size());
        IconTextColoured(check.Unconfirmed() == 0 ? Icon::kCheckCircle : Icon::kWarning,
                         check.Unconfirmed() == 0 ? kGood : kWarn, line);
        for (const ic::CheckedNumber& number : check.numbers) {
            ImGui::TextColored(number.confirmed ? kGood : kBad, "  %s", number.text.c_str());
            ImGui::SameLine();
            ImGui::PushTextWrapPos(0.0f);
            if (number.confirmed) {
                ImGui::TextDisabled("%s", number.source.c_str());
            } else {
                ImGui::TextDisabled("not measured by the program - do not rely on it");
            }
            ImGui::PopTextWrapPos();
        }
    }

    // Algorithms it names: where each really stands in the measured table.
    const std::vector<ic::AdvisorEntry>& entries = advisor_.MeasuredEntries();
    for (ic::ClassifierKind kind : check.classifiers) {
        const ic::AdvisorEntry* top = nullptr;
        for (const ic::AdvisorEntry& entry : entries) {
            if (entry.classifier_kind == kind &&
                (top == nullptr || entry.accuracy > top->accuracy)) {
                top = &entry;
            }
        }
        if (top == nullptr) {
            ImGui::TextDisabled("  %s: not in a benchmark table yet - press Benchmark",
                                ic::ClassifierKindName(kind));
            continue;
        }
        std::size_t better = 0;
        for (const ic::AdvisorEntry& entry : entries) {
            better += entry.accuracy > top->accuracy ? 1 : 0;
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(better == 0 ? kGood : ImGui::GetStyleColorVec4(ImGuiCol_Text),
                           "  %s: best measured %.1f%% on %s, place %zu of %zu by accuracy",
                           ic::ClassifierKindName(kind), top->accuracy * 100.0f,
                           ic::FeatureKindName(top->feature_kind), better + 1, entries.size());
        ImGui::PopTextWrapPos();
    }

    // Settings it advises: not facts yet, so each gets a button that measures it.
    const bool same_classifier = training_.Spec().classifier_kind == turn.classifier;
    const std::vector<ic::SweepAxis> axes = ic::SweepAxes(turn.classifier);
    for (const ic::SuggestedValue& suggestion : check.suggestions) {
        const auto axis = std::find_if(axes.begin(), axes.end(), [&](const ic::SweepAxis& a) {
            return suggestion.parameter == a.id;
        });
        if (axis == axes.end()) {
            continue;
        }
        // An answer that only restates what is set ("now k = 3") reads the same as
        // advice, and there is nothing to measure it against.
        float current = 0.0f;
        if (same_classifier && ic::GetParameter(training_.CurrentSpec(), axis->id, &current) &&
            std::abs(current - suggestion.value) <= 1e-6f * std::max(1.0f, std::abs(current))) {
            ImGui::TextDisabled("  names the current setting, %s = %s", axis->label,
                                ic::FormatValue(*axis, suggestion.value).c_str());
            continue;
        }
        ImGui::TextColored(kWarn, "  advises %s = %s", axis->label,
                           ic::FormatValue(*axis, suggestion.value).c_str());
        ImGui::SameLine();
        ImGui::PushID(suggestion.parameter.c_str());
        ImGui::BeginDisabled(!same_classifier || verify_.Running() || training_.Running());
        if (ImGui::SmallButton("Measure it")) {
            verify_.RequestSweep(suggestion.parameter, suggestion.value);
        }
        ImGui::EndDisabled();
        ImGui::PopID();
    }

    if (check.numbers.empty() && check.classifiers.empty() && check.suggestions.empty()) {
        ImGui::TextDisabled("Nothing to check: no figures, algorithms or settings are named.");
    }
    ImGui::Unindent();
}

void AssistantPanel::Draw() {
    Collect();
    CollectModels();

    if (!ImGui::Begin(AppShell::kAssistant)) {
        ImGui::End();
        return;
    }

    // Asked once when the panel is first shown, not when the settings are opened: with
    // the settings folded away, the chat would otherwise have no model to talk to.
    if (!models_listed_ && settings_.provider == AssistantProvider::kOllama) {
        RefreshModels();
    }

    DrawSettings();

    DrawQuestions();

    const float input_height = ImGui::GetFrameHeightWithSpacing() * 2.2f;
    if (ImGui::BeginChild("conversation", ImVec2(0.0f, -input_height), ImGuiChildFlags_Borders)) {
        if (history_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
            ImGui::TextWrapped("%s", kHowToAsk.Get(HelpLanguage()));
            ImGui::PopStyleColor();
        }
        for (std::size_t index = 0; index < history_.size(); ++index) {
            const ChatMessage& message = history_[index].message;
            const bool user = message.role == "user";
            if (user) {
                ImGui::PushStyleColor(ImGuiCol_Text, kUser);
            }
            ImGui::TextUnformatted(user ? "You" : "Assistant");
            if (user) {
                ImGui::PopStyleColor();
            }
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(message.content.c_str());
            // What the retries could not clean is at least not passed off as clean.
            if (!user) {
                const std::string mixed = ic::MixedLanguage(message.content);
                if (!mixed.empty()) {
                    ImGui::TextColored(kWarn, "Mixes in another language (%s): read it with care.", mixed.c_str());
                }
            }
            ImGui::PopTextWrapPos();
            if (!user) {
                ImGui::PushID(static_cast<int>(index));
                DrawCheck(history_[index]);
                // Everything the model was given for this answer, word for word: an answer
                // can only be judged against what it was told, and a wrong one traced to it.
                const Turn& turn = history_[index];
                if (!turn.context.empty() && ImGui::TreeNode("What the model was shown")) {
                    if (ImGui::SmallButton("Copy")) {
                        ImGui::SetClipboardText((std::string(kSystemPrompt) + "\n\n" + turn.context).c_str());
                    }
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                    ImGui::TextUnformatted(turn.context.c_str());
                    ImGui::PopStyleColor();
                    ImGui::PopTextWrapPos();
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::Spacing();
        }
        if (waiting_) {
            ImGui::TextDisabled("Thinking...");
        }
        if (!error_.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kBad, "%s", error_.c_str());
            ImGui::PopTextWrapPos();
        }
        if (scroll_to_bottom_) {
            ImGui::SetScrollHereY(1.0f);
            scroll_to_bottom_ = false;
        }
    }
    ImGui::EndChild();

    ImGui::SetNextItemWidth(-90.0f);
    const bool entered = ImGui::InputTextWithHint("##question", "Ask a question...", input_,
                                                  sizeof(input_),
                                                  ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    ImGui::BeginDisabled(waiting_);
    const bool clicked = IconButton(Icon::kChevronRight, "Send");
    ImGui::EndDisabled();
    if ((entered || clicked) && !waiting_) {
        Send(input_);
        input_[0] = '\0';
    }

    ImGui::End();
}

}  // namespace gui
