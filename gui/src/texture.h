#pragma once

#include "ic/image.h"

namespace gui {

// Owns one OpenGL texture and uploads decoded images into it.
class Texture {
public:
    Texture() = default;
    ~Texture();

    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;

    void Upload(const ic::Image& image);
    void Reset();

    unsigned int Id() const { return id_; }
    bool Valid() const { return id_ != 0; }
    int Width() const { return width_; }
    int Height() const { return height_; }

private:
    unsigned int id_ = 0;
    int width_ = 0;
    int height_ = 0;
};

}  // namespace gui
