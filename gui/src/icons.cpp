#include "icons.h"

#include "imgui_internal.h"

#include <cmath>
#include <initializer_list>

namespace gui {
namespace {

// Every icon is authored on a 24x24 grid, the same one the design mockups used, and
// scaled to whatever size the caller asks for.
constexpr float kGrid = 24.0f;

class Pen {
public:
    Pen(ImDrawList* draw_list, ImVec2 origin, float size, ImU32 colour)
        : dl_(draw_list),
          o_(origin),
          s_(size / kGrid),
          col_(colour),
          // Keeps the stroke visually constant across sizes without going sub-pixel.
          w_(ImMax(1.0f, size / 13.0f)) {}

    ImVec2 P(float x, float y) const { return ImVec2(o_.x + x * s_, o_.y + y * s_); }

    void Line(float x1, float y1, float x2, float y2) const {
        dl_->AddLine(P(x1, y1), P(x2, y2), col_, w_);
    }

    void Rect(float x1, float y1, float x2, float y2, float rounding = 0.0f) const {
        dl_->AddRect(P(x1, y1), P(x2, y2), col_, rounding * s_, 0, w_);
    }

    void RectFilled(float x1, float y1, float x2, float y2, float rounding = 0.0f) const {
        dl_->AddRectFilled(P(x1, y1), P(x2, y2), col_, rounding * s_);
    }

    void Circle(float cx, float cy, float r) const {
        dl_->AddCircle(P(cx, cy), r * s_, col_, 0, w_);
    }

    void Dot(float cx, float cy, float r) const {
        dl_->AddCircleFilled(P(cx, cy), r * s_, col_);
    }

    void Ellipse(float cx, float cy, float rx, float ry) const {
        dl_->AddEllipse(P(cx, cy), ImVec2(rx * s_, ry * s_), col_, 0.0f, 0, w_);
    }

    void Path(std::initializer_list<ImVec2> points, bool closed = false) const {
        for (const ImVec2& point : points) {
            dl_->PathLineTo(P(point.x, point.y));
        }
        dl_->PathStroke(col_, closed ? ImDrawFlags_Closed : 0, w_);
    }

    void PathFilled(std::initializer_list<ImVec2> points) const {
        for (const ImVec2& point : points) {
            dl_->PathLineTo(P(point.x, point.y));
        }
        dl_->PathFillConvex(col_);
    }

    // Angles in degrees, zero pointing right and growing clockwise on screen.
    void Arc(float cx, float cy, float r, float from, float to) const {
        dl_->PathArcTo(P(cx, cy), r * s_, from * IM_PI / 180.0f, to * IM_PI / 180.0f, 24);
        dl_->PathStroke(col_, 0, w_);
    }

    float Width() const { return w_; }

private:
    ImDrawList* dl_;
    ImVec2 o_;
    float s_;
    ImU32 col_;
    float w_;
};

void PaintFolder(const Pen& p, bool open) {
    p.Path({{3, 8}, {3, 5}, {9.5f, 5}, {11.5f, 8}});
    if (open) {
        p.Path({{3, 8}, {21, 8}, {19, 19}, {3, 19}}, true);
    } else {
        p.Rect(3, 8, 21, 19, 2);
    }
}

void PaintImage(const Pen& p) {
    p.Rect(3, 4, 21, 20, 2);
    p.Circle(8.5f, 9.5f, 1.6f);
    p.Path({{4, 18}, {9, 13}, {13, 17}, {16, 14}, {20, 18}});
}

void PaintGear(const Pen& p) {
    p.Circle(12, 12, 3.2f);
    for (int i = 0; i < 8; ++i) {
        const float a = static_cast<float>(i) * IM_PI / 4.0f;
        const float c = std::cos(a);
        const float s = std::sin(a);
        p.Line(12 + c * 5.6f, 12 + s * 5.6f, 12 + c * 9.0f, 12 + s * 9.0f);
    }
}

void PaintBrain(const Pen& p) {
    p.Line(6, 6, 18, 12);
    p.Line(6, 12, 18, 12);
    p.Line(6, 18, 18, 12);
    p.Line(6, 6, 6, 12);
    p.Line(6, 12, 6, 18);
    p.Dot(6, 6, 2.2f);
    p.Dot(6, 12, 2.2f);
    p.Dot(6, 18, 2.2f);
    p.Dot(18, 12, 2.6f);
}

void PaintPuzzle(const Pen& p) {
    // One jigsaw piece: a square with a knob on the right and a socket on the bottom.
    p.Path({{4, 4}, {14, 4}, {14, 8}});
    p.Arc(16.4f, 9.6f, 2.6f, 235, 485);
    p.Path({{14, 11.2f}, {14, 14}, {20, 14}, {20, 20}, {13.6f, 20}});
    p.Arc(12, 18.4f, 2.6f, 35, 145);
    p.Path({{10.4f, 20}, {4, 20}, {4, 4}});
}

void PaintScale(const Pen& p) {
    p.Line(12, 5, 12, 20);
    p.Line(5, 7.5f, 19, 7.5f);
    p.Dot(12, 5, 1.4f);
    p.Path({{2.8f, 14}, {5.8f, 8}, {8.8f, 14}}, true);
    p.Path({{15.2f, 14}, {18.2f, 8}, {21.2f, 14}}, true);
    p.Line(8, 20, 16, 20);
}

void PaintDatabase(const Pen& p) {
    p.Ellipse(12, 6, 8, 3);
    p.Line(4, 6, 4, 18);
    p.Line(20, 6, 20, 18);
    p.Arc(12, 12, 8.0f, 20, 160);
    p.Arc(12, 18, 8.0f, 20, 160);
}

void PaintHistory(const Pen& p) {
    p.Arc(12, 12, 8.5f, 300, 640);
    p.Path({{3.5f, 7}, {3.5f, 12}, {8.5f, 12}});
    p.Path({{12, 7.5f}, {12, 12}, {15.5f, 14}});
}

void PaintFlask(const Pen& p) {
    p.Line(9, 3, 15, 3);
    p.Path({{10, 3}, {10, 9.5f}, {5.5f, 18}, {7, 20.5f}, {17, 20.5f}, {18.5f, 18}, {14, 9.5f}, {14, 3}});
    p.Line(7.4f, 15.5f, 16.6f, 15.5f);
}

void PaintRefresh(const Pen& p) {
    p.Arc(12, 12, 8.0f, 300, 600);
    p.Path({{4, 7.5f}, {4, 12}, {8.5f, 12}});
}

void PaintEye(const Pen& p) {
    p.Path({{2.5f, 12}, {6, 7}, {12, 5.5f}, {18, 7}, {21.5f, 12}});
    p.Path({{2.5f, 12}, {6, 17}, {12, 18.5f}, {18, 17}, {21.5f, 12}});
    p.Circle(12, 12, 3.0f);
}

}  // namespace

const char* IconName(Icon icon) {
    switch (icon) {
        case Icon::kFolder:       return "folder";
        case Icon::kFolderOpen:   return "folder-open";
        case Icon::kImage:        return "image";
        case Icon::kPlay:         return "play";
        case Icon::kStop:         return "stop";
        case Icon::kChart:        return "chart";
        case Icon::kSave:         return "save";
        case Icon::kGear:         return "gear";
        case Icon::kBrain:        return "brain";
        case Icon::kPuzzle:       return "puzzle";
        case Icon::kTarget:       return "target";
        case Icon::kScale:        return "scale";
        case Icon::kClock:        return "clock";
        case Icon::kXCircle:      return "x-circle";
        case Icon::kCheck:        return "check";
        case Icon::kCheckCircle:  return "check-circle";
        case Icon::kCrop:         return "crop";
        case Icon::kLayers:       return "layers";
        case Icon::kCpu:          return "cpu";
        case Icon::kDatabase:     return "database";
        case Icon::kTerminal:     return "terminal";
        case Icon::kHistory:      return "history";
        case Icon::kFlask:        return "flask";
        case Icon::kGrid:         return "grid";
        case Icon::kZap:          return "zap";
        case Icon::kInfo:         return "info";
        case Icon::kWarning:      return "warning";
        case Icon::kFilter:       return "filter";
        case Icon::kTrash:        return "trash";
        case Icon::kRefresh:      return "refresh";
        case Icon::kDownload:     return "download";
        case Icon::kUpload:       return "upload";
        case Icon::kEye:          return "eye";
        case Icon::kSliders:      return "sliders";
        case Icon::kSearch:       return "search";
        case Icon::kPlus:         return "plus";
        case Icon::kMinus:        return "minus";
        case Icon::kChevronRight: return "chevron-right";
        case Icon::kChevronDown:  return "chevron-down";
        case Icon::kWindow:       return "window";
        case Icon::kCount:        break;
    }
    return "unknown";
}

void PaintIcon(ImDrawList* draw_list, ImVec2 top_left, float size, Icon icon, ImU32 colour) {
    const Pen p(draw_list, top_left, size, colour);

    switch (icon) {
        case Icon::kFolder:
            PaintFolder(p, false);
            break;
        case Icon::kFolderOpen:
            PaintFolder(p, true);
            break;
        case Icon::kImage:
            PaintImage(p);
            break;
        case Icon::kPlay:
            p.PathFilled({{7, 4.5f}, {19.5f, 12}, {7, 19.5f}});
            break;
        case Icon::kStop:
            p.RectFilled(6.5f, 6.5f, 17.5f, 17.5f, 2);
            break;
        case Icon::kChart:
            p.Line(3, 20.5f, 21, 20.5f);
            p.Line(5.5f, 20.5f, 5.5f, 11);
            p.Line(11, 20.5f, 11, 4);
            p.Line(16.5f, 20.5f, 16.5f, 14);
            break;
        case Icon::kSave:
            p.Path({{5, 4}, {16, 4}, {20, 8}, {20, 20}, {5, 20}}, true);
            p.Path({{8.5f, 4}, {8.5f, 9.5f}, {15.5f, 9.5f}, {15.5f, 4}});
            p.Rect(8.5f, 14, 16.5f, 20, 1);
            break;
        case Icon::kGear:
            PaintGear(p);
            break;
        case Icon::kBrain:
            PaintBrain(p);
            break;
        case Icon::kPuzzle:
            PaintPuzzle(p);
            break;
        case Icon::kTarget:
            p.Circle(12, 12, 8.8f);
            p.Circle(12, 12, 4.8f);
            p.Dot(12, 12, 1.6f);
            break;
        case Icon::kScale:
            PaintScale(p);
            break;
        case Icon::kClock:
            p.Circle(12, 12, 8.8f);
            p.Line(12, 6.5f, 12, 12);
            p.Line(12, 12, 15.8f, 14.2f);
            break;
        case Icon::kXCircle:
            p.Circle(12, 12, 8.8f);
            p.Line(8.8f, 8.8f, 15.2f, 15.2f);
            p.Line(15.2f, 8.8f, 8.8f, 15.2f);
            break;
        case Icon::kCheck:
            p.Path({{4.5f, 12.5f}, {9.5f, 17.5f}, {19.5f, 6.5f}});
            break;
        case Icon::kCheckCircle:
            p.Circle(12, 12, 8.8f);
            p.Path({{7.8f, 12.2f}, {10.8f, 15.2f}, {16.4f, 9}});
            break;
        case Icon::kCrop:
            p.Path({{6.5f, 2}, {6.5f, 17.5f}, {22, 17.5f}});
            p.Path({{2, 6.5f}, {17.5f, 6.5f}, {17.5f, 22}});
            break;
        case Icon::kLayers:
            p.Path({{12, 3}, {21, 8}, {12, 13}, {3, 8}}, true);
            p.Path({{3, 13}, {12, 18}, {21, 13}});
            p.Path({{3, 17}, {12, 22}, {21, 17}});
            break;
        case Icon::kCpu:
            p.Rect(6.5f, 6.5f, 17.5f, 17.5f, 1.5f);
            p.Rect(10, 10, 14, 14, 0.5f);
            for (int i = 0; i < 3; ++i) {
                const float t = 9.0f + static_cast<float>(i) * 3.0f;
                p.Line(t, 6.5f, t, 3.5f);
                p.Line(t, 17.5f, t, 20.5f);
                p.Line(6.5f, t, 3.5f, t);
                p.Line(17.5f, t, 20.5f, t);
            }
            break;
        case Icon::kDatabase:
            PaintDatabase(p);
            break;
        case Icon::kTerminal:
            p.Rect(2.5f, 4, 21.5f, 20, 2);
            p.Path({{6.5f, 9.5f}, {9.5f, 12.5f}, {6.5f, 15.5f}});
            p.Line(12.5f, 15.5f, 17.5f, 15.5f);
            break;
        case Icon::kHistory:
            PaintHistory(p);
            break;
        case Icon::kFlask:
            PaintFlask(p);
            break;
        case Icon::kGrid:
            p.Rect(3.5f, 3.5f, 11, 11, 1);
            p.Rect(13, 3.5f, 20.5f, 11, 1);
            p.Rect(3.5f, 13, 11, 20.5f, 1);
            p.Rect(13, 13, 20.5f, 20.5f, 1);
            break;
        case Icon::kZap:
            p.Path({{13.5f, 2}, {4.5f, 13.5f}, {11, 13.5f}, {10.5f, 22}, {19.5f, 10.5f}, {13, 10.5f}}, true);
            break;
        case Icon::kInfo:
            p.Circle(12, 12, 8.8f);
            p.Line(12, 11, 12, 16.5f);
            p.Dot(12, 7.8f, 1.1f);
            break;
        case Icon::kWarning:
            p.Path({{12, 3.5f}, {22, 20.5f}, {2, 20.5f}}, true);
            p.Line(12, 9.5f, 12, 15);
            p.Dot(12, 17.8f, 1.1f);
            break;
        case Icon::kFilter:
            p.Path({{3, 4.5f}, {21, 4.5f}, {14, 12.5f}, {14, 19}, {10, 21}, {10, 12.5f}}, true);
            break;
        case Icon::kTrash:
            p.Line(3.5f, 6.5f, 20.5f, 6.5f);
            p.Path({{9, 6.5f}, {9, 3.5f}, {15, 3.5f}, {15, 6.5f}});
            p.Path({{5.5f, 6.5f}, {6.8f, 20.5f}, {17.2f, 20.5f}, {18.5f, 6.5f}});
            p.Line(10, 10.5f, 10.4f, 17);
            p.Line(14, 10.5f, 13.6f, 17);
            break;
        case Icon::kRefresh:
            PaintRefresh(p);
            break;
        case Icon::kDownload:
            p.Path({{12, 3.5f}, {12, 15}});
            p.Path({{7, 10.5f}, {12, 15.5f}, {17, 10.5f}});
            p.Path({{3.5f, 18}, {3.5f, 20.5f}, {20.5f, 20.5f}, {20.5f, 18}});
            break;
        case Icon::kUpload:
            p.Path({{12, 15.5f}, {12, 4}});
            p.Path({{7, 8.5f}, {12, 3.5f}, {17, 8.5f}});
            p.Path({{3.5f, 18}, {3.5f, 20.5f}, {20.5f, 20.5f}, {20.5f, 18}});
            break;
        case Icon::kEye:
            PaintEye(p);
            break;
        case Icon::kSliders:
            p.Line(3.5f, 7.5f, 20.5f, 7.5f);
            p.Line(3.5f, 16.5f, 20.5f, 16.5f);
            p.Dot(9, 7.5f, 2.4f);
            p.Dot(16, 16.5f, 2.4f);
            break;
        case Icon::kSearch:
            p.Circle(10.5f, 10.5f, 6.5f);
            p.Line(15.4f, 15.4f, 20.5f, 20.5f);
            break;
        case Icon::kPlus:
            p.Line(12, 5, 12, 19);
            p.Line(5, 12, 19, 12);
            break;
        case Icon::kMinus:
            p.Line(5, 12, 19, 12);
            break;
        case Icon::kChevronRight:
            p.Path({{9.5f, 5.5f}, {16, 12}, {9.5f, 18.5f}});
            break;
        case Icon::kChevronDown:
            p.Path({{5.5f, 9.5f}, {12, 16}, {18.5f, 9.5f}});
            break;
        case Icon::kWindow:
            p.Rect(3, 4.5f, 21, 19.5f, 2);
            p.Line(3, 9, 21, 9);
            p.Dot(6, 6.8f, 0.9f);
            p.Dot(8.6f, 6.8f, 0.9f);
            break;
        case Icon::kCount:
            break;
    }
}

void DrawIcon(Icon icon, ImU32 colour, float size) {
    if (size <= 0.0f) {
        size = ImGui::GetTextLineHeight();
    }
    if (colour == 0) {
        colour = ImGui::GetColorU32(ImGuiCol_Text);
    }

    const ImVec2 position = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(size, size));
    PaintIcon(ImGui::GetWindowDrawList(), position, size, icon, colour);
}

void IconText(Icon icon, const char* text, ImU32 colour) {
    DrawIcon(icon, colour);
    ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
    if (colour == 0) {
        ImGui::TextUnformatted(text);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, colour);
        ImGui::TextUnformatted(text);
        ImGui::PopStyleColor();
    }
}

void IconTextColoured(Icon icon, const ImVec4& colour, const char* text) {
    IconText(icon, text, ImGui::GetColorU32(colour));
}

namespace {

// Shared by the button flavours: reserves room for the icon, then paints the icon and
// label over the frame so both stay aligned whatever the padding is.
bool DrawIconButton(Icon icon, const char* label, ImVec2 size, bool small) {
    ImGuiStyle& style = ImGui::GetStyle();
    const float icon_size = ImGui::GetTextLineHeight();
    const float gap = style.ItemInnerSpacing.x;
    const ImVec2 text = ImGui::CalcTextSize(label, nullptr, true);
    const ImVec2 padding = small ? ImVec2(style.FramePadding.x, 0.0f) : style.FramePadding;

    ImVec2 frame(text.x + icon_size + gap + padding.x * 2.0f,
                 ImMax(text.y, icon_size) + padding.y * 2.0f);
    if (size.x > 0.0f) {
        frame.x = size.x;
    }
    if (size.y > 0.0f) {
        frame.y = size.y;
    }

    const ImVec2 position = ImGui::GetCursorScreenPos();

    // The icon is part of the identity: icon-only buttons all share the empty label,
    // and without it a Load and a Delete side by side would be the same widget, so
    // the second could never be pressed.
    ImGui::PushID(label);
    ImGui::PushID(static_cast<int>(icon));
    const bool pressed = ImGui::Button("##icon_button", frame);
    ImGui::PopID();
    ImGui::PopID();

    const ImU32 colour = ImGui::GetColorU32(ImGuiCol_Text);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    const float content = text.x + icon_size + gap;
    const float start = position.x + ImMax(padding.x, (frame.x - content) * 0.5f);
    const float centre = position.y + frame.y * 0.5f;

    PaintIcon(draw_list, ImVec2(start, centre - icon_size * 0.5f), icon_size, icon, colour);
    draw_list->AddText(ImVec2(start + icon_size + gap, centre - text.y * 0.5f), colour, label);

    return pressed;
}

}  // namespace

bool IconButton(Icon icon, const char* label, const ImVec2& size) {
    return DrawIconButton(icon, label, size, false);
}

bool IconSmallButton(Icon icon, const char* label) {
    return DrawIconButton(icon, label, ImVec2(0.0f, 0.0f), true);
}

bool IconMenuItem(Icon icon, const char* label, const char* shortcut, bool selected,
                  bool enabled) {
    const ImVec2 position = ImGui::GetCursorScreenPos();
    const float icon_size = ImGui::GetTextLineHeight();
    const float indent = icon_size + ImGui::GetStyle().ItemInnerSpacing.x;

    ImGui::Indent(indent);
    const bool pressed = ImGui::MenuItem(label, shortcut, selected, enabled);
    ImGui::Unindent(indent);

    const ImU32 colour = ImGui::GetColorU32(enabled ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    PaintIcon(ImGui::GetWindowDrawList(),
              ImVec2(position.x, position.y + ImGui::GetStyle().FramePadding.y), icon_size,
              icon, colour);

    return pressed;
}

bool BeginIconTabItem(Icon icon, const char* label, bool* open, ImGuiTabItemFlags flags) {
    // The tab reserves space through a padded label, then the icon is painted into the
    // gap once the tab's final rectangle is known.
    char padded[128];
    ImFormatString(padded, IM_ARRAYSIZE(padded), "     %s", label);

    const bool visible = ImGui::BeginTabItem(padded, open, flags);

    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    const float icon_size = ImGui::GetTextLineHeight();
    const ImU32 colour = ImGui::GetColorU32(visible ? ImGuiCol_Text : ImGuiCol_TextDisabled);

    PaintIcon(ImGui::GetWindowDrawList(),
              ImVec2(min.x + ImGui::GetStyle().FramePadding.x,
                     (min.y + max.y) * 0.5f - icon_size * 0.5f),
              icon_size, icon, colour);

    return visible;
}

}  // namespace gui
