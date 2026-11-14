#pragma once

#include "icons.h"

#include <string>
#include <vector>

namespace gui {

// One reading on the status bar: an icon, a short text, and an optional colour.
struct StatusItem {
    Icon icon = Icon::kInfo;
    std::string text;
    ImU32 colour = 0;
};

struct ShellActions {
    bool open_dataset = false;
    bool run_experiment = false;
    bool run_benchmark = false;
    bool stop = false;
    bool export_csv = false;
    bool reset_layout = false;
    bool quit = false;
};

// The full-screen host: menu bar, toolbar, dock space and status bar. Every other
// panel is an ordinary window that docks into the space this leaves.
class AppShell {
public:
    // Call once per frame before any panel. Returns the actions the user triggered.
    ShellActions Begin(bool running, bool has_dataset, bool has_result);
    void End(const std::vector<StatusItem>& status, const std::string& trailing);

    // Names the panels must use so the default layout can place them.
    static const char* kDataset;
    static const char* kModels;
    static const char* kImage;
    static const char* kTraining;
    static const char* kBenchmark;
    static const char* kAnalysis;
    static const char* kAdvisor;
    static const char* kTuner;
    static const char* kAssistant;
    static const char* kReference;
    static const char* kVerify;
    static const char* kExplain;
    static const char* kLog;

    bool ShowIconGallery() const { return show_icons_; }
    void SetShowIconGallery(bool value) { show_icons_ = value; }

private:
    void DrawMenuBar(ShellActions& actions, bool running, bool has_result);
    void DrawToolbar(ShellActions& actions, bool running, bool has_dataset, bool has_result);
    void BuildDefaultLayout(unsigned int dock_id);

    bool layout_built_ = false;
    bool rebuild_layout_ = false;
    bool show_icons_ = false;
};

// Small window listing every icon with its name, used to check them at a glance.
void DrawIconGallery(bool* open);

// The log panel, docked like any other.
void DrawLogPanel();

}  // namespace gui
