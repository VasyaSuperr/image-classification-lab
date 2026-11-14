#include "active_model.h"
#include "advisor_panel.h"
#include "assistant_panel.h"
#include "analysis_panel.h"
#include "app_shell.h"
#include "dataset_panel.h"
#include "explain_panel.h"
#include "image_panel.h"
#include "log.h"
#include "models_panel.h"
#include "reference_panel.h"
#include "training_panel.h"
#include "tuner_panel.h"
#include "verify_panel.h"

#include "ic/gpu.h"
#include "ic/parallel.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

void OnGlfwError(int code, const char* description) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, description);
    gui::Log::Instance().Error("glfw", description);
}

void OnFileDropped(GLFWwindow* window, int count, const char** paths) {
    if (count <= 0) {
        return;
    }
    auto* panel = static_cast<gui::ImagePanel*>(glfwGetWindowUserPointer(window));
    panel->Load(std::filesystem::path(paths[0]));
}

void ApplyStyle() {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();

    style.WindowRounding = 0.0f;
    style.ChildRounding = 4.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 4.0f;
    style.ScrollbarRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.WindowPadding = ImVec2(8.0f, 8.0f);
    style.FramePadding = ImVec2(7.0f, 3.0f);
    style.ItemSpacing = ImVec2(7.0f, 5.0f);
    style.ItemInnerSpacing = ImVec2(6.0f, 5.0f);
    style.CellPadding = ImVec2(6.0f, 2.5f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg]          = ImVec4(0.078f, 0.078f, 0.094f, 1.00f);
    c[ImGuiCol_ChildBg]           = ImVec4(0.078f, 0.078f, 0.094f, 1.00f);
    c[ImGuiCol_PopupBg]           = ImVec4(0.086f, 0.086f, 0.110f, 0.98f);
    c[ImGuiCol_Border]            = ImVec4(0.157f, 0.157f, 0.212f, 1.00f);
    c[ImGuiCol_FrameBg]           = ImVec4(0.039f, 0.039f, 0.067f, 1.00f);
    c[ImGuiCol_FrameBgHovered]    = ImVec4(0.110f, 0.137f, 0.208f, 1.00f);
    c[ImGuiCol_FrameBgActive]     = ImVec4(0.137f, 0.184f, 0.286f, 1.00f);
    c[ImGuiCol_TitleBg]           = ImVec4(0.102f, 0.102f, 0.141f, 1.00f);
    c[ImGuiCol_TitleBgActive]     = ImVec4(0.137f, 0.157f, 0.216f, 1.00f);
    c[ImGuiCol_MenuBarBg]         = ImVec4(0.102f, 0.102f, 0.141f, 1.00f);
    c[ImGuiCol_Button]            = ImVec4(0.133f, 0.133f, 0.188f, 1.00f);
    c[ImGuiCol_ButtonHovered]     = ImVec4(0.180f, 0.204f, 0.294f, 1.00f);
    c[ImGuiCol_ButtonActive]      = ImVec4(0.224f, 0.271f, 0.404f, 1.00f);
    c[ImGuiCol_Header]            = ImVec4(0.090f, 0.188f, 0.361f, 1.00f);
    c[ImGuiCol_HeaderHovered]     = ImVec4(0.125f, 0.239f, 0.439f, 1.00f);
    c[ImGuiCol_HeaderActive]      = ImVec4(0.161f, 0.294f, 0.522f, 1.00f);
    c[ImGuiCol_Tab]               = ImVec4(0.102f, 0.102f, 0.141f, 1.00f);
    c[ImGuiCol_TabHovered]        = ImVec4(0.161f, 0.294f, 0.522f, 1.00f);
    c[ImGuiCol_DockingPreview]    = ImVec4(0.302f, 0.553f, 0.988f, 0.45f);
    c[ImGuiCol_DockingEmptyBg]    = ImVec4(0.055f, 0.055f, 0.071f, 1.00f);
    c[ImGuiCol_TableHeaderBg]     = ImVec4(0.102f, 0.102f, 0.141f, 1.00f);
    c[ImGuiCol_TableBorderStrong] = ImVec4(0.157f, 0.157f, 0.212f, 1.00f);
    c[ImGuiCol_TableBorderLight]  = ImVec4(0.110f, 0.110f, 0.149f, 1.00f);
    c[ImGuiCol_TableRowBgAlt]     = ImVec4(1.000f, 1.000f, 1.000f, 0.022f);
    c[ImGuiCol_CheckMark]         = ImVec4(0.302f, 0.553f, 0.988f, 1.00f);
    c[ImGuiCol_SliderGrab]        = ImVec4(0.302f, 0.553f, 0.988f, 1.00f);
    c[ImGuiCol_SliderGrabActive]  = ImVec4(0.404f, 0.627f, 1.000f, 1.00f);
    c[ImGuiCol_PlotLines]         = ImVec4(0.302f, 0.553f, 0.988f, 1.00f);
    c[ImGuiCol_PlotHistogram]     = ImVec4(0.302f, 0.553f, 0.988f, 1.00f);
    c[ImGuiCol_Separator]         = ImVec4(0.157f, 0.157f, 0.212f, 1.00f);
    c[ImGuiCol_Text]              = ImVec4(0.910f, 0.910f, 0.933f, 1.00f);
    c[ImGuiCol_TextDisabled]      = ImVec4(0.545f, 0.545f, 0.612f, 1.00f);
}

}  // namespace

int main(int argc, char** argv) {
    glfwSetErrorCallback(OnGlfwError);
    if (!glfwInit()) {
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window =
        glfwCreateWindow(1600, 950, "Image Classification Lab", nullptr, nullptr);
    if (window == nullptr) {
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    // The built-in font covers ASCII only, so a Cyrillic class name, folder or chat
    // message came out as question marks. A system font is merged in behind it as a
    // fallback: the interface keeps its look and every layout its measured widths,
    // and any glyph the default lacks is taken from the second font on demand.
    ImGui::GetIO().Fonts->AddFontDefault();
    for (const char* path : {"C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/segoeui.ttf"}) {
        if (std::filesystem::exists(path)) {
            ImFontConfig merge;
            merge.MergeMode = true;
            ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 13.0f, &merge);
            break;
        }
    }

    ApplyStyle();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    gui::Log::Instance().Ok("start", "Image Classification Lab ready");
    gui::Log::Instance().Info(
        "cpu", std::to_string(ic::HardwareThreadCount()) + " hardware threads available");

    // Which processor the timings in this session will refer to, stated once at the
    // start rather than left for the user to infer from how fast something felt.
    const ic::GpuInfo& gpu = ic::GpuStatus();
    if (gpu.available) {
        gui::Log::Instance().Ok("gpu", gpu.name + ", " + gpu.detail);
    } else {
        gui::Log::Instance().Info("gpu", gpu.detail);
    }

    {
        gui::AppShell shell;
        gui::ActiveModel active_model;
        gui::DatasetPanel dataset_panel;
        gui::TrainingPanel training_panel(dataset_panel, active_model);
        gui::ImagePanel image_panel(active_model);
        gui::ModelsPanel models_panel(dataset_panel, training_panel, active_model);
        gui::AnalysisPanel analysis_panel(dataset_panel, training_panel);
        gui::AdvisorPanel advisor_panel(training_panel);
        gui::TunerPanel tuner_panel(dataset_panel, training_panel);
        gui::VerifyPanel verify_panel(dataset_panel, training_panel, tuner_panel);
        gui::ReferencePanel reference_panel(training_panel);
        gui::ExplainPanel explain_panel(dataset_panel, training_panel, active_model, image_panel);
        gui::AssistantPanel assistant_panel(dataset_panel, training_panel, advisor_panel,
                                            tuner_panel, verify_panel);

        glfwSetWindowUserPointer(window, &image_panel);
        glfwSetDropCallback(window, OnFileDropped);

        // Paths may be given in either order; a flag asks for an experiment as soon as
        // the dataset finishes loading, which makes a demo reproducible from a shortcut.
        // The dataset is loaded after every flag is read, so --limit and --grayscale
        // apply whether they come before or after the folder.
        bool auto_run = false;
        bool auto_benchmark = false;
        std::string dataset_argument;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--run") {
                auto_run = true;
            } else if (argument == "--benchmark") {
                auto_benchmark = true;
            } else if (argument == "--grayscale") {
                dataset_panel.SetGrayscale(true);
            } else if (argument == "--limit" && i + 1 < argc) {
                dataset_panel.SetMaxPerClass(std::max(0, std::atoi(argv[++i])));
            } else if (std::filesystem::is_directory(argument)) {
                dataset_argument = argument;
            } else {
                image_panel.Load(argument);
            }
        }
        if (!dataset_argument.empty()) {
            dataset_panel.Load(dataset_argument);
        }

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            const gui::ShellActions actions =
                shell.Begin(training_panel.Running() || tuner_panel.Running() ||
                                verify_panel.Running(),
                            !dataset_panel.GetDataset().Empty(),
                            training_panel.HasResult());

            if (actions.quit) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
            }
            if (actions.open_dataset) {
                dataset_panel.TriggerOpen();
            }
            if (actions.run_experiment) {
                training_panel.TriggerRun();
            }
            if (actions.run_benchmark) {
                training_panel.TriggerBenchmark();
            }
            if (actions.stop) {
                training_panel.TriggerStop();
                tuner_panel.TriggerStop();
                verify_panel.TriggerStop();
            }
            if (actions.export_csv) {
                training_panel.TriggerExport();
            }

            if ((auto_run || auto_benchmark) && !dataset_panel.GetDataset().Empty() &&
                !training_panel.Running()) {
                if (auto_benchmark) {
                    training_panel.TriggerBenchmark();
                } else {
                    training_panel.TriggerRun();
                }
                auto_run = false;
                auto_benchmark = false;
            }

            dataset_panel.Draw();
            image_panel.Draw();
            assistant_panel.Draw();
            reference_panel.Draw();
            training_panel.Draw();
            tuner_panel.Draw();
            verify_panel.Draw();
            explain_panel.Draw();
            analysis_panel.Draw();
            training_panel.DrawBenchmarkPanel();
            advisor_panel.Draw();
            models_panel.Draw();
            gui::DrawLogPanel();

            if (shell.ShowIconGallery()) {
                bool open = true;
                gui::DrawIconGallery(&open);
                shell.SetShowIconGallery(open);
            }

            shell.End(training_panel.StatusItems(dataset_panel),
                      training_panel.StatusTrailing());

            ImGui::Render();

            int width = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            glViewport(0, 0, width, height);
            glClearColor(0.055f, 0.055f, 0.071f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            glfwSwapBuffers(window);
        }
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
