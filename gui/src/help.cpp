#include "help.h"

#include "imgui.h"

namespace gui {
namespace {

// Ukrainian first: the explanations are for someone meeting the algorithm for the
// first time, and that reader is more likely to be reading in Ukrainian.
ic::Language g_language = ic::Language::kUkrainian;

// labelled: the two texts are a parameter's "what it is" and "how to set it", and are
// headed so; other help is two plain paragraphs.
void Tooltip(const char* title, const char* first, const char* second, bool labelled = false) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (!ImGui::IsItemHovered()) {
        return;
    }
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
    ImGui::TextUnformatted(title);
    ImGui::Separator();
    const ImVec4 heading(0.55f, 0.75f, 1.0f, 1.0f);
    if (labelled) {
        ImGui::TextColored(heading, "%s", g_language == ic::Language::kUkrainian ? "Що це" : "What it is");
    }
    ImGui::TextUnformatted(first);
    ImGui::Spacing();
    if (labelled) {
        ImGui::TextColored(heading, "%s", g_language == ic::Language::kUkrainian ? "Як налаштувати" : "How to set it");
        ImGui::TextUnformatted(second);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
        ImGui::TextUnformatted(second);
        ImGui::PopStyleColor();
    }
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

}  // namespace

ic::Language HelpLanguage() {
    return g_language;
}

void SetHelpLanguage(ic::Language language) {
    g_language = language;
}

void DrawLanguageSwitch() {
    if (ImGui::RadioButton("UA", g_language == ic::Language::kUkrainian)) {
        g_language = ic::Language::kUkrainian;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("EN", g_language == ic::Language::kEnglish)) {
        g_language = ic::Language::kEnglish;
    }
}

void HelpMarker(const char* parameter_id) {
    const ic::ParameterInfo* info = ic::FindParameter(parameter_id);
    if (info == nullptr) {
        return;
    }
    Tooltip(info->label, info->meaning.Get(g_language), info->effect.Get(g_language), true);
}

void HelpMarker(const char* title, const ic::Text& first, const ic::Text& second) {
    Tooltip(title, first.Get(g_language), second.Get(g_language));
}

}  // namespace gui
