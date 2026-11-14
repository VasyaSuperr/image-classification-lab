#pragma once

#include "imgui.h"

namespace gui {

// Every icon the interface uses. They are drawn as vector paths rather than loaded
// from an icon font: no font file to ship, no atlas merging, and they stay crisp at
// any size the window is scaled to.
enum class Icon {
    kFolder,
    kFolderOpen,
    kImage,
    kPlay,
    kStop,
    kChart,
    kSave,
    kGear,
    kBrain,
    kPuzzle,
    kTarget,
    kScale,
    kClock,
    kXCircle,
    kCheck,
    kCheckCircle,
    kCrop,
    kLayers,
    kCpu,
    kDatabase,
    kTerminal,
    kHistory,
    kFlask,
    kGrid,
    kZap,
    kInfo,
    kWarning,
    kFilter,
    kTrash,
    kRefresh,
    kDownload,
    kUpload,
    kEye,
    kSliders,
    kSearch,
    kPlus,
    kMinus,
    kChevronRight,
    kChevronDown,
    kWindow,
    kCount,
};

const char* IconName(Icon icon);

// Paints an icon into an arbitrary draw list. Size is the box the icon fills.
void PaintIcon(ImDrawList* draw_list, ImVec2 top_left, float size, Icon icon, ImU32 colour);

// Emits an icon as a regular ImGui item, vertically centred on the text line.
// A colour of zero means the current text colour.
void DrawIcon(Icon icon, ImU32 colour = 0, float size = 0.0f);

// Icon followed by text, spaced like a single item.
void IconText(Icon icon, const char* text, ImU32 colour = 0);
void IconTextColoured(Icon icon, const ImVec4& colour, const char* text);

bool IconButton(Icon icon, const char* label, const ImVec2& size = ImVec2(0.0f, 0.0f));
bool IconSmallButton(Icon icon, const char* label);
bool IconMenuItem(Icon icon, const char* label, const char* shortcut = nullptr,
                  bool selected = false, bool enabled = true);

// Tab bar item label with a leading icon. Returns what BeginTabItem returns.
bool BeginIconTabItem(Icon icon, const char* label, bool* open = nullptr,
                      ImGuiTabItemFlags flags = 0);

}  // namespace gui
