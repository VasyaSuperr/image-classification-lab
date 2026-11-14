#include "app_shell.h"

#include "log.h"

#include "imgui.h"
#include "imgui_internal.h"

namespace gui {

const char* AppShell::kDataset = "Dataset";
const char* AppShell::kModels = "Models";
const char* AppShell::kImage = "Image";
const char* AppShell::kTraining = "Training";
const char* AppShell::kBenchmark = "Benchmark";
const char* AppShell::kAnalysis = "Analysis";
const char* AppShell::kAdvisor = "Advisor";
const char* AppShell::kTuner = "Auto-tune";
const char* AppShell::kAssistant = "Assistant";
const char* AppShell::kReference = "Reference";
const char* AppShell::kVerify = "Verify";
const char* AppShell::kExplain = "How it works";
const char* AppShell::kLog = "Log";

namespace {

constexpr const char* kHostWindow = "##host";
constexpr const char* kDockSpace = "##dockspace";

// Every panel in the order the Window menu lists them. A docked panel is only a tab,
// and the three helpers share nodes with busier panels, so without a list here they
// were easy to miss entirely.
struct PanelEntry {
    const char* const* name;
    Icon icon;
};

const PanelEntry kPanels[] = {
    {&AppShell::kDataset, Icon::kDatabase},   {&AppShell::kModels, Icon::kSave},
    {&AppShell::kImage, Icon::kImage},        {&AppShell::kTraining, Icon::kPlay},
    {&AppShell::kBenchmark, Icon::kGrid},     {&AppShell::kAnalysis, Icon::kChart},
    {&AppShell::kAdvisor, Icon::kScale},      {&AppShell::kTuner, Icon::kSliders},
    {&AppShell::kAssistant, Icon::kTerminal}, {&AppShell::kReference, Icon::kInfo},
    {&AppShell::kVerify, Icon::kCheckCircle}, {&AppShell::kExplain, Icon::kEye},
    {&AppShell::kLog, Icon::kHistory},
};

Icon PanelIcon(const char* name) {
    for (const PanelEntry& panel : kPanels) {
        if (*panel.name == name) {
            return panel.icon;
        }
    }
    return Icon::kWindow;
}

float StatusBarHeight() {
    return ImGui::GetTextLineHeight() + ImGui::GetStyle().FramePadding.y * 2.0f + 2.0f;
}

}  // namespace

ShellActions AppShell::Begin(bool running, bool has_dataset, bool has_result) {
    ShellActions actions;

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

    const ImGuiWindowFlags flags =
        ImGuiWindowFlags_MenuBar | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

    ImGui::Begin(kHostWindow, nullptr, flags);
    ImGui::PopStyleVar(3);

    DrawMenuBar(actions, running, has_result);
    DrawToolbar(actions, running, has_dataset, has_result);

    const ImGuiID dock_id = ImGui::GetID(kDockSpace);
    const ImVec2 available = ImGui::GetContentRegionAvail();
    ImGui::DockSpace(dock_id, ImVec2(available.x, available.y - StatusBarHeight()),
                     ImGuiDockNodeFlags_None);

    if (!layout_built_ || rebuild_layout_) {
        layout_built_ = true;
        rebuild_layout_ = false;
        BuildDefaultLayout(dock_id);
    }

    if (actions.reset_layout) {
        rebuild_layout_ = true;
    }

    return actions;
}

void AppShell::End(const std::vector<StatusItem>& status, const std::string& trailing) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
    ImGui::BeginChild("##status", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar);

    ImGui::SetCursorPos(ImVec2(8.0f, ImGui::GetStyle().FramePadding.y));

    for (std::size_t i = 0; i < status.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0f, 10.0f);
            ImGui::TextDisabled("|");
            ImGui::SameLine(0.0f, 10.0f);
        }
        IconText(status[i].icon, status[i].text.c_str(), status[i].colour);
    }

    if (!trailing.empty()) {
        const float width = ImGui::CalcTextSize(trailing.c_str()).x;
        ImGui::SameLine(ImGui::GetContentRegionAvail().x - width + ImGui::GetCursorPosX() -
                        ImGui::GetStyle().ItemSpacing.x);
        ImGui::TextDisabled("%s", trailing.c_str());
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    ImGui::End();
}

void AppShell::DrawMenuBar(ShellActions& actions, bool running, bool has_result) {
    if (!ImGui::BeginMenuBar()) {
        return;
    }

    if (ImGui::BeginMenu("File")) {
        if (IconMenuItem(Icon::kFolder, "Open dataset…", "Ctrl+O")) {
            actions.open_dataset = true;
        }
        if (IconMenuItem(Icon::kDownload, "Export results as CSV…", "Ctrl+E", false,
                         has_result)) {
            actions.export_csv = true;
        }
        ImGui::Separator();
        if (IconMenuItem(Icon::kXCircle, "Quit", "Alt+F4")) {
            actions.quit = true;
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Experiment")) {
        if (IconMenuItem(Icon::kPlay, "Run", "F5", false, !running)) {
            actions.run_experiment = true;
        }
        if (IconMenuItem(Icon::kGrid, "Benchmark every combination", "F6", false, !running)) {
            actions.run_benchmark = true;
        }
        if (IconMenuItem(Icon::kStop, "Stop", "Esc", false, running)) {
            actions.stop = true;
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Window")) {
        ImGui::SeparatorText("Panels");
        for (const PanelEntry& panel : kPanels) {
            if (IconMenuItem(panel.icon, *panel.name)) {
                // Focusing a docked window also selects its tab.
                ImGui::SetWindowFocus(*panel.name);
            }
        }
        ImGui::Separator();
        if (IconMenuItem(Icon::kWindow, "Reset layout")) {
            actions.reset_layout = true;
        }
        ImGui::Separator();
        IconMenuItem(Icon::kEye, "Icon gallery", nullptr, show_icons_);
        if (ImGui::IsItemClicked()) {
            show_icons_ = !show_icons_;
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Help")) {
        // Where to look first when the screen means nothing yet.
        if (IconMenuItem(PanelIcon(kReference), "Reference: every algorithm and setting")) {
            ImGui::SetWindowFocus(kReference);
        }
        if (IconMenuItem(PanelIcon(kExplain), "How it works: one image, step by step")) {
            ImGui::SetWindowFocus(kExplain);
        }
        ImGui::Separator();
        IconMenuItem(Icon::kInfo, "Built with MSVC 14.51", nullptr, false, false);
        IconMenuItem(Icon::kCpu, "Dear ImGui docking branch", nullptr, false, false);
        ImGui::EndMenu();
    }

    ImGui::EndMenuBar();
}

void AppShell::DrawToolbar(ShellActions& actions, bool running, bool has_dataset,
                           bool has_result) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
    ImGui::BeginChild("##toolbar",
                      ImVec2(0.0f, ImGui::GetFrameHeight() + ImGui::GetStyle().WindowPadding.y),
                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);

    ImGui::SetCursorPos(ImVec2(6.0f, ImGui::GetStyle().WindowPadding.y * 0.5f));

    if (IconButton(Icon::kFolder, "Open")) {
        actions.open_dataset = true;
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(running || !has_dataset);
    if (IconButton(Icon::kPlay, "Run")) {
        actions.run_experiment = true;
    }
    ImGui::SameLine();
    if (IconButton(Icon::kGrid, "Benchmark")) {
        actions.run_benchmark = true;
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!running);
    if (IconButton(Icon::kStop, "Stop")) {
        actions.stop = true;
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!has_result);
    if (IconButton(Icon::kDownload, "Export CSV")) {
        actions.export_csv = true;
    }
    ImGui::EndDisabled();

    // The helpers get their own buttons: each shares a dock node with a panel that is
    // open far more often, so its tab is the one nobody clicks.
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    for (const char* helper : {kExplain, kReference, kAdvisor, kTuner, kVerify, kAssistant}) {
        ImGui::SameLine();
        if (IconButton(PanelIcon(helper), helper)) {
            ImGui::SetWindowFocus(helper);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void AppShell::BuildDefaultLayout(unsigned int dock_id) {
    ImGui::DockBuilderRemoveNode(dock_id);
    ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock_id, ImGui::GetMainViewport()->WorkSize);

    // Left column holds the data, the bottom strip the wide tables, and the centre is
    // split between the image and the controls that act on it.
    ImGuiID left = 0;
    ImGuiID centre = 0;
    ImGui::DockBuilderSplitNode(dock_id, ImGuiDir_Left, 0.21f, &left, &centre);

    ImGuiID bottom = 0;
    ImGui::DockBuilderSplitNode(centre, ImGuiDir_Down, 0.34f, &bottom, &centre);

    ImGuiID left_bottom = 0;
    ImGui::DockBuilderSplitNode(left, ImGuiDir_Down, 0.45f, &left_bottom, &left);

    ImGuiID image = 0;
    ImGui::DockBuilderSplitNode(centre, ImGuiDir_Left, 0.32f, &image, &centre);

    ImGuiID bottom_right = 0;
    ImGui::DockBuilderSplitNode(bottom, ImGuiDir_Right, 0.28f, &bottom_right, &bottom);

    ImGui::DockBuilderDockWindow(kDataset, left);
    ImGui::DockBuilderDockWindow(kModels, left_bottom);
    ImGui::DockBuilderDockWindow(kImage, image);
    ImGui::DockBuilderDockWindow(kAssistant, image);
    ImGui::DockBuilderDockWindow(kReference, image);
    ImGui::DockBuilderDockWindow(kTraining, centre);
    ImGui::DockBuilderDockWindow(kTuner, centre);
    ImGui::DockBuilderDockWindow(kVerify, centre);
    ImGui::DockBuilderDockWindow(kExplain, centre);
    ImGui::DockBuilderDockWindow(kAnalysis, bottom);
    ImGui::DockBuilderDockWindow(kBenchmark, bottom);
    ImGui::DockBuilderDockWindow(kAdvisor, bottom);
    ImGui::DockBuilderDockWindow(kLog, bottom_right);

    ImGui::DockBuilderFinish(dock_id);

    Log::Instance().Info("layout", "default dock layout built");
}

void DrawIconGallery(bool* open) {
    ImGui::SetNextWindowSize(ImVec2(520.0f, 420.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Icon gallery", open)) {
        ImGui::End();
        return;
    }

    static float size = 24.0f;
    ImGui::SetNextItemWidth(200.0f);
    ImGui::SliderFloat("Size", &size, 10.0f, 64.0f, "%.0f px");
    ImGui::Separator();

    const int columns = ImMax(1, static_cast<int>(ImGui::GetContentRegionAvail().x /
                                                  (size + 90.0f)));
    if (ImGui::BeginTable("icons", columns)) {
        for (int i = 0; i < static_cast<int>(Icon::kCount); ++i) {
            const Icon icon = static_cast<Icon>(i);
            ImGui::TableNextColumn();
            DrawIcon(icon, 0, size);
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", IconName(icon));
        }
        ImGui::EndTable();
    }

    ImGui::End();
}

void DrawLogPanel() {
    if (!ImGui::Begin(AppShell::kLog)) {
        ImGui::End();
        return;
    }

    static bool follow = true;
    ImGui::Checkbox("Follow", &follow);
    ImGui::SameLine();
    if (IconSmallButton(Icon::kTrash, "Clear")) {
        Log::Instance().Clear();
    }
    ImGui::SameLine();
    const std::size_t warnings = Log::Instance().WarningCount();
    const std::size_t errors = Log::Instance().ErrorCount();
    if (errors > 0) {
        ImGui::TextColored(ImVec4(0.97f, 0.44f, 0.44f, 1.0f), "%zu errors", errors);
    } else if (warnings > 0) {
        ImGui::TextColored(ImVec4(0.98f, 0.75f, 0.14f, 1.0f), "%zu warnings", warnings);
    } else {
        ImGui::TextDisabled("no warnings");
    }

    ImGui::Separator();

    if (ImGui::BeginChild("##entries", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                          ImGuiWindowFlags_HorizontalScrollbar)) {
        const std::vector<LogEntry> entries = Log::Instance().Snapshot();

        for (const LogEntry& entry : entries) {
            ImGui::TextDisabled("%s", entry.time.c_str());
            ImGui::SameLine(0.0f, 8.0f);

            ImVec4 colour(0.55f, 0.82f, 0.93f, 1.0f);
            if (entry.level == LogLevel::kOk) {
                colour = ImVec4(0.29f, 0.87f, 0.50f, 1.0f);
            } else if (entry.level == LogLevel::kWarn) {
                colour = ImVec4(0.98f, 0.75f, 0.14f, 1.0f);
            } else if (entry.level == LogLevel::kError) {
                colour = ImVec4(0.97f, 0.44f, 0.44f, 1.0f);
            }

            ImGui::TextColored(colour, "%-7s", entry.tag.c_str());
            ImGui::SameLine(0.0f, 8.0f);
            ImGui::TextUnformatted(entry.message.c_str());
        }

        // Only stick to the bottom while the user has not scrolled away themselves.
        if (follow && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0f) {
            ImGui::SetScrollHereY(1.0f);
        }
    }
    ImGui::EndChild();

    ImGui::End();
}

}  // namespace gui
