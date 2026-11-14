#include "reference_panel.h"

#include "app_shell.h"
#include "help.h"
#include "icons.h"

#include "imgui.h"

#include <string>

namespace gui {
namespace {

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kAccent(0.55f, 0.75f, 1.0f, 1.0f);

const ic::Text kIdea = {"What it is", "Що це"};
const ic::Text kMethod = {"How it works", "Як працює"};
const ic::Text kStrengths = {"Strengths", "Сильні сторони"};
const ic::Text kWeaknesses = {"Weaknesses", "Слабкі сторони"};
const ic::Text kParameters = {"Parameters", "Параметри"};
const ic::Text kWhen = {"When to use it", "Коли застосовувати"};
const ic::Text kSelected = {"Selected now", "Обрано зараз"};
const ic::Text kRun = {"Run settings (every classifier)", "Налаштування прогону (для всіх)"};
const ic::Text kAll = {"All classifiers", "Усі класифікатори"};
const ic::Text kAllFeatures = {"All feature representations", "Усі подання ознак"};
const ic::Text kHint = {
    "Hover the (?) next to any control in Training for the same explanation in place.",
    "Наведіть курсор на (?) біля будь-якого елемента в Training, щоб побачити це пояснення "
    "на місці."};

void Paragraph(const ic::Text& heading, const ic::Text& body, const ImVec4& colour) {
    ImGui::TextColored(colour, "%s", heading.Get(HelpLanguage()));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(body.Get(HelpLanguage()));
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
}

void DrawParameters(std::span<const ic::ParameterInfo> parameters) {
    for (const ic::ParameterInfo& parameter : parameters) {
        ImGui::Bullet();
        ImGui::TextUnformatted(parameter.label);
        ImGui::Indent();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", L("What it is:", "Що це:"));
        ImGui::TextUnformatted(parameter.meaning.Get(HelpLanguage()));
        ImGui::TextDisabled("%s", L("How to set it:", "Як налаштувати:"));
        ImGui::TextUnformatted(parameter.effect.Get(HelpLanguage()));
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        ImGui::Unindent();
    }
    ImGui::Spacing();
}

void DrawClassifier(ic::ClassifierKind kind) {
    const ic::ClassifierInfo& info = ic::Describe(kind);
    Paragraph(kIdea, info.idea, kAccent);
    Paragraph(kMethod, info.training, kAccent);
    Paragraph(kStrengths, info.strengths, kGood);
    Paragraph(kWeaknesses, info.weaknesses, kWarn);
    ImGui::TextColored(kAccent, "%s", kParameters.Get(HelpLanguage()));
    DrawParameters(info.parameters);
}

std::string Header(const ic::Text& label, const char* id) {
    return std::string(label.Get(HelpLanguage())) + "###" + id;
}

void DrawFeature(ic::FeatureKind kind) {
    const ic::FeatureInfo& info = ic::Describe(kind);
    Paragraph(kIdea, info.idea, kAccent);
    Paragraph(kWhen, info.when, kAccent);
}

}  // namespace

ReferencePanel::ReferencePanel(const TrainingPanel& training_panel) : training_(training_panel) {}

void ReferencePanel::Draw() {
    if (!ImGui::Begin(AppShell::kReference)) {
        ImGui::End();
        return;
    }

    DrawLanguageSwitch();
    ImGui::SameLine();
    ImGui::TextDisabled("%s", kSelected.Get(HelpLanguage()));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", kHint.Get(HelpLanguage()));
    ImGui::PopTextWrapPos();

    const ic::ExperimentSpec& spec = training_.Spec();

    ImGui::SeparatorText(ic::ClassifierKindName(spec.classifier_kind));
    DrawClassifier(spec.classifier_kind);

    // The CNN ignores the selector, and explaining HOG under it would suggest otherwise.
    const ic::FeatureKind features = spec.classifier_kind == ic::ClassifierKind::kCnn
                                         ? ic::FeatureKind::kRawPixels
                                         : spec.feature_kind;
    ImGui::SeparatorText(ic::FeatureKindName(features));
    DrawFeature(features);

    // The id after ### keeps a header open when the language, and so its label, changes.
    if (ImGui::CollapsingHeader(Header(kRun, "run").c_str())) {
        DrawParameters(ic::RunParameters());
    }

    if (ImGui::CollapsingHeader(Header(kAll, "classifiers").c_str())) {
        for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
            if (ImGui::TreeNode(ic::ClassifierKindName(kind))) {
                DrawClassifier(kind);
                ImGui::TreePop();
            }
        }
    }

    if (ImGui::CollapsingHeader(Header(kAllFeatures, "features").c_str())) {
        for (ic::FeatureKind kind : ic::kAllFeatureKinds) {
            if (ImGui::TreeNode(ic::FeatureKindName(kind))) {
                DrawFeature(kind);
                ImGui::TreePop();
            }
        }
    }

    ImGui::End();
}

}  // namespace gui
