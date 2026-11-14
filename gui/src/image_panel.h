#pragma once

#include "active_model.h"
#include "texture.h"

#include "ic/crop.h"
#include "ic/image.h"

#include <filesystem>
#include <string>

namespace gui {

// One image, the crop tools that act on it, and what the active model makes of it.
class ImagePanel {
public:
    explicit ImagePanel(const ActiveModel& model) : model_(model) {}

    void Load(const std::filesystem::path& path);
    void Draw();

    // The image as it stands after any crop, and a counter that changes whenever it
    // does, so a reader can tell a new image from the same one without comparing pixels.
    const ic::Image& CurrentImage() const { return current_; }
    int Version() const { return version_; }

private:
    void DrawToolbar();
    void DrawFileInfo();
    void DrawCanvas();
    void DrawPrediction();
    void Apply(const ic::Rect& rect);
    void RefreshPreview();

    const ActiveModel& model_;

    std::filesystem::path path_;
    std::string error_;
    std::uintmax_t file_bytes_ = 0;

    ic::Image original_;
    ic::Image current_;
    int version_ = 0;
    Texture texture_;

    // The downscaled image the model is actually handed, shown beside the full one so
    // a wrong preprocessing setting is visible rather than merely suspected.
    Texture preview_;
    int preview_size_ = 0;
    int preview_channels_ = 0;

    ic::Rect selection_;
    int drag_origin_x_ = 0;
    int drag_origin_y_ = 0;

    int auto_mode_index_ = 0;
    int threshold_ = 40;
};

}  // namespace gui
